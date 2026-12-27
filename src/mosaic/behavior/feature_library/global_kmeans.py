"""
GlobalKMeansClustering feature.

Extracted from features.py as part of feature_library modularization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, Literal, NotRequired, TypedDict, final

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.cluster import KMeans as _SklearnKMeans

from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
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
from mosaic.core.pipeline.types.feature import TemplateRows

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
    "The number of clusters. Fitting raises when the templates have fewer rows than k, "
    "and recipe validation refuses a k above what an extract-templates step can write."
)

_RANDOM_STATE_DESCRIPTION = "The random seed for k-means initialization."

_N_INIT_DESCRIPTION = (
    "How many k-means initializations to run, keeping the best. auto "
    "leaves the count to the implementation's own default policy: "
    "scikit-learn's on cpu and cuML's on cuda."
)

_MAX_ITER_DESCRIPTION = "The maximum number of iterations for one k-means run."

_DEVICE_DESCRIPTION = (
    "The compute device. cpu fits with scikit-learn. cuda places the step on a "
    "GPU lane and fits with cuML's GPU k-means, which requires cuML 25.02 or "
    "newer and refuses the run where cuML is not installed. A cuda run never "
    "applies or reuses a scikit-learn fit."
)

_LABEL_ARTIFACT_POINTS_DESCRIPTION = (
    "Assign a cluster label to every template point used for fitting."
)


type KMeansImplementation = Literal["scikit-learn", "cuml"]
"""The library whose estimator a bundle holds."""

_INSTALL_CUML = (
    "Install cuML (RAPIDS, 25.02 or newer, built for your CUDA version) as "
    "docs/installation.md describes, or set device to cpu."
)


class KMeansModelBundle(TypedDict):
    kmeans: _SklearnKMeans
    feature_columns: list[str]
    version: str
    implementation: NotRequired[KMeansImplementation]
    """The library that fit ``kmeans``. A bundle written before it was recorded has none."""


class CumlNotInstalled(ClassifiedError, ImportError):
    """``device="cuda"`` was asked for on an installation without cuML."""

    error_kind: ClassVar[ErrorKind] = "unavailable"


def _fitting_class(device: Literal["cpu", "cuda"]) -> type[_SklearnKMeans]:
    """Return the KMeans class that fits on ``device``.

    Raises:
        CumlNotInstalled: ``device`` is ``"cuda"`` and cuML cannot be imported.
            No other implementation fits in its place, because the run id names
            the device and not the library.
    """
    if device == "cpu":
        return _SklearnKMeans
    try:
        from cuml.cluster import (  # pyright: ignore[reportMissingImports]
            KMeans as _CumlKMeans,  # pyright: ignore[reportUnknownVariableType]
        )
    except ImportError as error:
        msg = f"[global-kmeans] device='cuda' fits with cuML, which is not importable. {_INSTALL_CUML}"
        raise CumlNotInstalled(msg) from error
    return _CumlKMeans  # pyright: ignore[reportUnknownVariableType]


def _implementation_of(bundle: KMeansModelBundle) -> KMeansImplementation:
    """The library that fit the bundle's estimator.

    Read from the recorded field, and from the estimator's module for a bundle
    that predates it.
    """
    recorded = bundle.get("implementation")
    if recorded is not None:
        return recorded
    root = type(bundle["kmeans"]).__module__.partition(".")[0]
    return "cuml" if root == "cuml" else "scikit-learn"


def _check_bundle_matches_device(
    bundle: KMeansModelBundle, device: Literal["cpu", "cuda"], where: Path, remedy: str
) -> None:
    """Refuse a scikit-learn fit under a ``device="cuda"`` run.

    A ``cpu`` run applies a bundle of either library, because a fitted model's
    centers are the same numbers to apply. A ``cuda`` run id means a cuML fit,
    so a scikit-learn estimator stored under it is refused.

    Raises:
        ValueError: ``device`` is ``"cuda"`` and the bundle holds a different
            library's estimator.
    """
    found = _implementation_of(bundle)
    if device == "cuda" and found != "cuml":
        msg = (
            f"[global-kmeans] {where} holds a {found} fit, and device='cuda' "
            f"means a cuML fit. {remedy}"
        )
        raise ValueError(msg)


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
    fitted_model_fields = ("model",)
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

        focus_parameters: ClassVar[tuple[str, ...]] = ("k",)

        templates: Annotated[
            TemplatesRef | None,
            Declared(_TEMPLATES_DESCRIPTION, descriptive_name="Templates to fit on"),
        ] = None
        model: Annotated[
            KMeansModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = Field(default_factory=KMeansModelArtifact)
        k: Annotated[
            int, Declared(_K_DESCRIPTION, descriptive_name="Number of clusters")
        ] = Field(default=100, ge=1)
        random_state: Annotated[
            int, Declared(_RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        n_init: Annotated[
            Literal["auto"] | int,
            Declared(
                _N_INIT_DESCRIPTION,
                descriptive_name="Number of k-means initializations",
            ),
        ] = "auto"
        max_iter: Annotated[
            int,
            Declared(
                _MAX_ITER_DESCRIPTION, descriptive_name="Maximum k-means iterations"
            ),
        ] = Field(default=300, ge=1)
        device: Annotated[
            Literal["cpu", "cuda"],
            Declared(_DEVICE_DESCRIPTION, descriptive_name="Compute device"),
        ] = "cpu"
        label_artifact_points: Annotated[
            bool,
            Declared(
                _LABEL_ARTIFACT_POINTS_DESCRIPTION,
                descriptive_name="Label the template points",
            ),
        ] = True
        pair_filter: Annotated[
            NNResult | None,
            Declared(
                PAIR_FILTER_DESCRIPTION, descriptive_name="Nearest-neighbor pair filter"
            ),
        ] = None

    def __init__(
        self,
        inputs: GlobalKMeansClustering.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None

        self._kmeans: _SklearnKMeans | None = None
        self._implementation: KMeansImplementation | None = None
        self._feature_columns: list[str] | None = None
        self._artifact_labels: np.ndarray | None = None
        self._templates: np.ndarray | None = None

    def fewest_template_rows(self) -> TemplateRows | None:
        """``k`` rows where the step fits, one for each cluster."""
        if self.params.model is not None:
            return None
        return TemplateRows(self.params.k, "k")

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._kmeans = None
        self._implementation = None
        self._feature_columns = None
        self._artifact_labels = None
        self._templates = None

        # Check for cached model
        cached_path = run_root / "model.joblib"
        if cached_path.exists():
            bundle: KMeansModelBundle = KMeansModelArtifact().from_path(cached_path)
            _check_bundle_matches_device(
                bundle,
                self.params.device,
                cached_path,
                f"Delete {cached_path} and run again to fit with cuML.",
            )
            self._kmeans = bundle["kmeans"]
            self._implementation = _implementation_of(bundle)
            self._feature_columns = bundle["feature_columns"]
            return True

        # Load pre-fitted model from artifact_paths
        if self.params.model is not None:
            path = named_model_file(self.name, self.params.model, artifact_paths)
            bundle = self.params.model.from_path(path)
            _check_bundle_matches_device(
                bundle,
                self.params.device,
                path,
                "Name a model that a device='cuda' run fit, or set device to cpu.",
            )
            self._kmeans = bundle["kmeans"]
            self._implementation = _implementation_of(bundle)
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

        KMeansCls = _fitting_class(self.params.device)
        self._kmeans = KMeansCls(
            n_clusters=self.params.k,
            n_init=self.params.n_init,
            random_state=self.params.random_state,
            max_iter=self.params.max_iter,
        ).fit(self._templates)
        self._implementation = (
            "cuml" if self.params.device == "cuda" else "scikit-learn"
        )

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
        if self._kmeans is None or self._implementation is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        bundle: KMeansModelBundle = {
            "kmeans": self._kmeans,
            "feature_columns": self._feature_columns or [],
            "version": self.version,
            "implementation": self._implementation,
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
