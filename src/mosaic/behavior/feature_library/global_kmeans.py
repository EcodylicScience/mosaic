"""
GlobalKMeansClustering feature.

Extracted from features.py as part of feature_library modularization.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, ClassVar, Literal, TypedDict, final

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.cluster import KMeans as _SklearnKMeans

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.column_contract import (
    NON_PAYLOAD_KEPT,
    Column,
    Payload,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GlobalModelParams,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    NNResult,
    NpzArtifact,
    NpzLoadSpec,
    ParquetArtifact,
    ParquetLoadSpec,
    Result,
    TemplatesRef,
)
from mosaic.core.params import Declared
from mosaic.core.pipeline.graph.compatibility import GpuWhen

from .helpers import ensure_columns, finite_rows, write_bundle
from ._pair_filter_descriptions import PAIR_FILTER_DESCRIPTION
from .named_model import named_model_file
from .registry import register_feature
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.pipeline._utils import atomic_savez

_TEMPLATES_DESCRIPTION = (
    "The templates artifact to fit the k-means model on. Mutually exclusive with model."
)

_MODEL_DESCRIPTION = (
    "A pre-fitted k-means model artifact to load instead of fitting one. "
    "Mutually exclusive with templates."
)

_K_DESCRIPTION = (
    "The number of clusters. Fitting raises when the templates have fewer rows than k."
)

_RANDOM_STATE_DESCRIPTION = "The random seed for k-means initialization."

_N_INIT_DESCRIPTION = (
    "How many k-means initializations to run, keeping the best. auto "
    "leaves the count to scikit-learn's own default policy."
)

_MAX_ITER_DESCRIPTION = "The maximum number of iterations for one k-means run."

_DEVICE_DESCRIPTION = (
    "The compute device. cuda places the step on a GPU lane and uses cuML's "
    "GPU-accelerated k-means when available, falling back to scikit-learn "
    "otherwise."
)

_LABEL_ARTIFACT_POINTS_DESCRIPTION = (
    "Assign a cluster label to every template point used for fitting."
)


class KMeansModelBundle(TypedDict):
    kmeans: _SklearnKMeans
    feature_columns: list[str]
    version: str


def _get_kmeans_class(device: str) -> type[_SklearnKMeans]:
    """Return the appropriate KMeans class for the requested device.

    When ``device="cuda"``, tries to import cuML's GPU-accelerated KMeans.
    Falls back to scikit-learn KMeans (with a warning) if cuML is unavailable.
    """
    if device == "cuda":
        try:
            from cuml.cluster import (  # pyright: ignore[reportMissingImports]
                KMeans as _CumlKMeans,  # pyright: ignore[reportUnknownVariableType]
            )

            return _CumlKMeans  # pyright: ignore[reportUnknownVariableType]
        except ImportError:
            print(
                "[global-kmeans] cuML not available; falling back to sklearn KMeans. "
                "Install cuml for GPU acceleration.",
                file=sys.stderr,
            )
    return _SklearnKMeans


class KMeansModelArtifact(JoblibArtifact[KMeansModelBundle]):
    """KMeans model (model.joblib)."""

    feature: str = "global-kmeans"
    pattern: str = "model.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


class KMeansClusterCentersArtifact(NpzArtifact):
    """Cluster center vectors (cluster_centers.npz)."""

    feature: str = "global-kmeans"
    pattern: str = "cluster_centers.npz"
    load: NpzLoadSpec = Field(default_factory=lambda: NpzLoadSpec(key="centers"))


class KMeansClusterSizesArtifact(ParquetArtifact):
    """Per-cluster sample counts (cluster_sizes.parquet)."""

    feature: str = "global-kmeans"
    pattern: str = "cluster_sizes.parquet"
    load: ParquetLoadSpec = Field(default_factory=ParquetLoadSpec)


class KMeansArtifactLabelsArtifact(NpzArtifact):
    """Labels for the artifact points used in fitting (artifact_labels.npz)."""

    feature: str = "global-kmeans"
    pattern: str = "artifact_labels.npz"
    load: NpzLoadSpec = Field(default_factory=lambda: NpzLoadSpec(key="labels"))


@final
@register_feature
class GlobalKMeansClustering:
    """
    Global K-Means clustering on templates loaded via load_state.
    Per-sequence cluster assignment is done in apply(). It is a clustering
    stage of a behavioral map that follows the approach of Berman et al. (2014),
    MotionMapper, with k-means in place of a watershed segmentation of a density
    estimate.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.global_kmeans.GlobalKMeansClustering.Params`.
    """

    category = "global"
    costly_fit = False  # cheap to refit, so a cleanup may remove a superseded run
    fits = True  # learns from its inputs, so a held-out group must stay out of its fit
    gpu_when = GpuWhen(field="device", values=("cuda",))  # a GPU lane only on cuda
    name: str = "global-kmeans"
    version: str = "0.5"
    parallelizable = False
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # Apply assigns a cluster from the template columns and keeps every other
    # column. Templates sampled from the same input contain its numeric payload
    # columns, which leaves the identity and bookkeeping ones.
    requires: ClassVar[tuple[Requirement, ...]] = (Column(C.frame_col), Payload())
    provides: ClassVar[Provides] = Provides(
        adds=(Column("cluster"),), conditional=NON_PAYLOAD_KEPT
    )
    ModelArtifact = KMeansModelArtifact
    ClusterCentersArtifact = KMeansClusterCentersArtifact
    ClusterSizesArtifact = KMeansClusterSizesArtifact
    ArtifactLabelsArtifact = KMeansArtifactLabelsArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "any"

    class Params(GlobalModelParams[KMeansModelArtifact]):
        """Global K-means clustering parameters."""

        templates: Annotated[TemplatesRef | None, Declared(_TEMPLATES_DESCRIPTION)] = (
            None
        )
        model: Annotated[KMeansModelArtifact | None, Declared(_MODEL_DESCRIPTION)] = (
            Field(default_factory=KMeansModelArtifact)
        )
        k: Annotated[int, Declared(_K_DESCRIPTION)] = Field(default=100, ge=1)
        random_state: Annotated[int, Declared(_RANDOM_STATE_DESCRIPTION)] = 42
        n_init: Annotated[Literal["auto"] | int, Declared(_N_INIT_DESCRIPTION)] = "auto"
        max_iter: Annotated[int, Declared(_MAX_ITER_DESCRIPTION)] = Field(
            default=300, ge=1
        )
        device: Annotated[
            str, Field(examples=["cpu", "cuda"]), Declared(_DEVICE_DESCRIPTION)
        ] = "cpu"
        label_artifact_points: Annotated[
            bool, Declared(_LABEL_ARTIFACT_POINTS_DESCRIPTION)
        ] = True
        pair_filter: Annotated[NNResult | None, Declared(PAIR_FILTER_DESCRIPTION)] = (
            None
        )

    def __init__(
        self,
        inputs: GlobalKMeansClustering.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None

        self._kmeans: _SklearnKMeans | None = None
        self._feature_columns: list[str] | None = None
        self._artifact_labels: np.ndarray | None = None
        self._templates: np.ndarray | None = None

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._kmeans = None
        self._feature_columns = None
        self._artifact_labels = None
        self._templates = None

        # Check for cached model
        cached_path = run_root / "model.joblib"
        if cached_path.exists():
            bundle: KMeansModelBundle = KMeansModelArtifact().from_path(cached_path)
            self._kmeans = bundle["kmeans"]
            self._feature_columns = bundle["feature_columns"]
            return True

        # Load pre-fitted model from artifact_paths
        if self.params.model is not None:
            path = named_model_file(self.name, self.params.model, artifact_paths)
            bundle = self.params.model.from_path(path)
            self._kmeans = bundle["kmeans"]
            self._feature_columns = bundle["feature_columns"]
            return True

        # Load templates from artifact_paths
        if self.params.templates is not None and "templates" in artifact_paths:
            df = self.params.templates.from_path(artifact_paths["templates"])
            self._feature_columns = list(df.columns)
            self._templates = df.to_numpy(dtype=np.float64)
            return False

        return False

    def fit(self, inputs: InputStream) -> None:
        if self._templates is None:
            msg = "[global-kmeans] No templates loaded. Check load_state."
            raise RuntimeError(msg)

        # Fitted on the rows that apply assigns, the finite ones.
        templates = self._templates.astype(np.float32, copy=False)
        self._templates = templates[finite_rows(templates)]

        if self._templates.shape[0] < self.params.k:
            msg = (
                f"Not enough finite templates to fit KMeans: "
                f"n={self._templates.shape[0]} of {templates.shape[0]} < "
                f"k={self.params.k}"
            )
            raise ValueError(msg)

        KMeansCls = _get_kmeans_class(self.params.device)
        self._kmeans = KMeansCls(
            n_clusters=self.params.k,
            n_init=self.params.n_init,
            random_state=self.params.random_state,
            max_iter=self.params.max_iter,
        ).fit(self._templates)

        if self.params.label_artifact_points:
            self._artifact_labels = self._kmeans.predict(self._templates)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._kmeans is None or self._feature_columns is None:
            msg = "GlobalKMeansClustering not fitted yet."
            raise RuntimeError(msg)

        ensure_columns(df, [C.frame_col] + self._feature_columns)

        arr = df[self._feature_columns].to_numpy(dtype=np.float32, copy=False)

        mask = finite_rows(arr)
        idx = np.flatnonzero(mask).tolist()
        valid = df.iloc[idx].reset_index(drop=True)
        meta_cols = sorted(set(valid.columns) - set(self._feature_columns))
        out = valid[meta_cols].copy()
        out["cluster"] = self._kmeans.predict(arr[mask])
        return out

    def save_state(self, run_root: Path) -> None:
        if self._kmeans is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        bundle: KMeansModelBundle = {
            "kmeans": self._kmeans,
            "feature_columns": self._feature_columns or [],
            "version": self.version,
        }

        centers = np.asarray(self._kmeans.cluster_centers_, dtype=np.float32)
        atomic_savez(run_root / "cluster_centers.npz", centers=centers)

        if self._artifact_labels is not None:
            atomic_savez(run_root / "artifact_labels.npz", labels=self._artifact_labels)
            uniq, cnt = np.unique(self._artifact_labels, return_counts=True)
            _ = write_parquet_atomic(
                pd.DataFrame({"cluster": uniq.astype(int), "count": cnt.astype(int)}),
                run_root / "cluster_sizes.parquet",
            )

        # The model goes last: its presence is what ``load_state`` tests for.
        write_bundle(run_root / "model.joblib", bundle)
