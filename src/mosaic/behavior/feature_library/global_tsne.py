"""GlobalTSNE feature."""

# openTSNE and faiss are untyped; suppress cascading Unknown errors from those libs.
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false, reportMissingImports=false

from __future__ import annotations

import gc
from pathlib import Path
from typing import Annotated, ClassVar, Self, TypedDict, final, override

import numpy as np
import pandas as pd
from openTSNE import TSNEEmbedding, affinity, initialization, nearest_neighbors
from pydantic import Field, model_validator

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.column_contract import (
    NON_PAYLOAD_KEPT,
    Column,
    ParamIs,
    Payload,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GlobalModelParams,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    NpzArtifact,
    NpzLoadSpec,
    Result,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import HASH_EXCLUDE, Declared, DeclaredModel, NestedParams
from mosaic.optional_dependency import require

from .helpers import ensure_columns, finite_rows, write_bundle
from .named_model import named_model_file
from .registry import register_feature
from mosaic.core.pipeline._utils import atomic_savez


# Annoy builds a different neighbor graph for each thread count, so the build
# uses this count whatever `n_jobs` is. A fit then depends on the templates and
# `random_state` alone.
ANNOY_BUILD_THREADS = 8


class _FaissKNNIndex:
    """FAISS-backed kNN index conforming to the openTSNE KNNIndex protocol.

    Conforms to ``openTSNE.nearest_neighbors.KNNIndex``:
    - ``__init__(data, k, ...)`` stores training data and k
    - ``build()`` builds the FAISS index and returns (indices, distances) for the training data
    - ``query(query, k)`` finds nearest neighbors of new points (used by ``prepare_partial``)
    - ``.k`` attribute is read by ``PerplexityBasedNN``

    Args:
        data: Training data points, shape (n, d).
        k: Number of nearest neighbors.
        use_gpu: If True, use a FAISS GPU index (requires faiss-gpu).
    """

    VALID_METRICS = ["euclidean"]

    def __init__(
        self, data: np.ndarray, k: int, use_gpu: bool = False, **kwargs: object
    ) -> None:
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.k = k
        self.n_samples = data.shape[0]
        self._use_gpu = use_gpu
        self._index: object = None

    @staticmethod
    def check_metric(metric: str) -> str:
        if metric != "euclidean":
            raise ValueError(
                f"_FaissKNNIndex only supports euclidean metric, got {metric!r}"
            )
        return metric

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        """Build FAISS index and return kNN for the training data."""
        # Guarded rather than a bare import: `knn_method` defaults to "annoy",
        # so this is reached only by a run that asked for faiss by name, and an
        # unguarded ModuleNotFoundError names a package no install instruction
        # here ever mentions.
        faiss = require("faiss", "faiss", 'the "faiss" kNN backend of global-tsne')

        d = self.data.shape[1]
        index = faiss.IndexFlatL2(d)
        if self._use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        index.add(self.data)
        self._index = index

        # Query k+1 neighbors (first result is the point itself)
        sq_dist, idx = index.search(self.data, self.k + 1)

        # Remove self-match (first column)
        indices = idx[:, 1:].astype(np.int64)
        distances = np.sqrt(np.maximum(sq_dist[:, 1:], 0)).astype(np.float64)

        return indices, distances

    def query(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Query nearest neighbors for new points against the built index."""
        query_f32 = np.ascontiguousarray(query, dtype=np.float32)
        sq_dist, idx = self._index.search(query_f32, k)  # pyright: ignore[reportAttributeAccessIssue]
        return idx.astype(np.int64), np.sqrt(np.maximum(sq_dist, 0)).astype(np.float64)


class TSNECoordsArtifact(NpzArtifact):
    """t-SNE coordinates of templates (global_tsne_templates.npz)."""

    feature: str = "global-tsne"
    pattern: str = "global_tsne_templates.npz"
    load: NpzLoadSpec = Field(default_factory=lambda: NpzLoadSpec(key="Y"))


_FIT_LEARNING_RATE_DESCRIPTION = (
    "The learning rate for the t-SNE embedding, forwarded to both "
    "optimization phases. The value auto makes openTSNE compute one from "
    "the template count and the exaggeration factor."
)

_FIT_EXAGGERATION_ITERS_DESCRIPTION = (
    "The number of iterations in the early exaggeration phase."
)

_FIT_EXAGGERATION_DESCRIPTION = (
    "The exaggeration factor during the early exaggeration phase, "
    "increasing the attractive force between nearby points to form more "
    "compact clusters."
)

_FIT_EXAGGERATION_MOMENTUM_DESCRIPTION = (
    "The momentum during the early exaggeration phase."
)

_FIT_ITERS_DESCRIPTION = (
    "The number of iterations in the refinement phase that follows early exaggeration."
)

_FIT_MOMENTUM_DESCRIPTION = "The momentum during the refinement phase."


class TSNEFitConfig(DeclaredModel):
    """openTSNE fitting parameters."""

    learning_rate: Annotated[
        float | str,
        Declared(_FIT_LEARNING_RATE_DESCRIPTION, descriptive_name="Learning rate"),
    ] = "auto"
    exaggeration_iters: Annotated[
        int,
        Declared(
            _FIT_EXAGGERATION_ITERS_DESCRIPTION,
            descriptive_name="Early exaggeration iterations",
        ),
    ] = Field(default=250, ge=1)
    exaggeration: Annotated[
        float,
        Declared(_FIT_EXAGGERATION_DESCRIPTION, descriptive_name="Exaggeration factor"),
    ] = Field(default=12.0, gt=0)
    exaggeration_momentum: Annotated[
        float,
        Declared(
            _FIT_EXAGGERATION_MOMENTUM_DESCRIPTION,
            descriptive_name="Early exaggeration momentum",
        ),
    ] = Field(default=0.5, ge=0)
    iters: Annotated[
        int, Declared(_FIT_ITERS_DESCRIPTION, descriptive_name="Number of iterations")
    ] = Field(default=750, ge=1)
    momentum: Annotated[
        float,
        Declared(_FIT_MOMENTUM_DESCRIPTION, descriptive_name="Optimizer momentum"),
    ] = Field(default=0.8, ge=0)


_MAP_K_DESCRIPTION = (
    "The number of nearest neighbors used to place a new point's initial "
    "position in the fitted embedding."
)

_MAP_ITERS_DESCRIPTION = (
    "The number of optimization iterations when mapping a new point into "
    "the fitted embedding."
)

_MAP_LEARNING_RATE_DESCRIPTION = (
    "The learning rate used when mapping a new point into the fitted embedding."
)

_MAP_EXAGGERATION_DESCRIPTION = (
    "The exaggeration factor used when mapping a new point into the fitted embedding."
)

_MAP_MOMENTUM_DESCRIPTION = (
    "The momentum used when mapping a new point into the fitted embedding."
)

_MAP_CHUNK_SIZE_DESCRIPTION = (
    "How many rows apply() maps into the fitted embedding in one prepare_partial "
    "call. It sets memory use. With knn_method annoy it does not change the "
    "result. With faiss or faiss-gpu, a different chunk size can change "
    "coordinates slightly, and the run id does not record it."
)


class TSNEMapConfig(NestedParams):
    """Parameters for mapping new points into the fitted embedding.

    ``chunk_size`` sets memory use and is left out of a run's identity.
    """

    k: Annotated[
        int,
        Declared(_MAP_K_DESCRIPTION, descriptive_name="Number of nearest neighbors"),
    ] = Field(default=25, ge=1)
    iters: Annotated[
        int, Declared(_MAP_ITERS_DESCRIPTION, descriptive_name="Number of iterations")
    ] = Field(default=100, ge=1)
    learning_rate: Annotated[
        float,
        Declared(_MAP_LEARNING_RATE_DESCRIPTION, descriptive_name="Learning rate"),
    ] = Field(default=1.0, gt=0)
    exaggeration: Annotated[
        float,
        Declared(_MAP_EXAGGERATION_DESCRIPTION, descriptive_name="Exaggeration factor"),
    ] = Field(default=2.0, gt=0)
    momentum: Annotated[
        float,
        Declared(_MAP_MOMENTUM_DESCRIPTION, descriptive_name="Optimizer momentum"),
    ] = Field(default=0.0, ge=0)
    chunk_size: Annotated[
        int,
        Declared(_MAP_CHUNK_SIZE_DESCRIPTION, descriptive_name="Rows mapped at once"),
    ] = Field(default=50_000, ge=1)

    @override
    def identity_dump(self) -> dict[str, object]:
        """The ``model_dump()`` without ``chunk_size``.

        Returns:
            The fields that enter the run id.
        """
        dumped = self.model_dump()
        del dumped["chunk_size"]
        return dumped


class TSNEModelBundle(TypedDict):
    embedding: TSNEEmbedding
    feature_columns: list[str]
    version: str


def _prepare_grid(embedding: TSNEEmbedding) -> None:
    """Give *embedding* the interpolation grid that mapping uses, if it has none.

    openTSNE centers an embedding when it prepares the grid, and its optimizer
    prepares a missing one during the first map, after ``prepare_partial`` has
    placed that chunk. Preparing it first puts every chunk and the saved template
    coordinates in one frame.
    """
    if embedding.interp_coeffs is None:
        embedding.prepare_interpolation_grid()


class TSNEModelArtifact(JoblibArtifact[TSNEModelBundle]):
    """Fitted t-SNE embedding model (embedding.joblib)."""

    feature: str = "global-tsne"
    pattern: str = "embedding.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


_MODEL_DESCRIPTION = (
    "A pre-fitted t-SNE embedding artifact to load, skipping the fit. "
    "Exactly one of templates and model must be given. Rows are mapped with "
    "this run's perplexity and mapping settings, not with those of the fit."
)

_RANDOM_STATE_DESCRIPTION = (
    "The random seed for PCA initialization and embedding optimization, "
    "and for neighbor search when knn_method is annoy."
)

_PERPLEXITY_DESCRIPTION = (
    "The t-SNE perplexity, controlling the effective number of nearest "
    "neighbors each point is compared against. A run given a model maps rows "
    "with its own value, so repeat the value of the fit."
)

_KNN_METHOD_DESCRIPTION = (
    "The nearest-neighbor backend. Known values are annoy, faiss and "
    "faiss-gpu. Any other value falls back to annoy."
)

_N_JOBS_DESCRIPTION = (
    "How many threads openTSNE uses to optimize the embedding and to map new "
    "points. It sets speed only and is not part of a run's identity. The "
    "Annoy neighbor search always builds with a fixed thread count. A run given "
    "a model maps with the thread count of the fit."
)

_MAP_ROWS_DESCRIPTION = (
    "Whether every row is mapped into the fitted embedding. When false, the run "
    "saves the embedding and the template coordinates and writes an empty table "
    "for each entry, and a later run maps rows by naming this one as model. "
    "That run must repeat this perplexity and set the mapping settings meant "
    "for it, because it takes neither from the fit. It cannot be false with a "
    "model, which fits nothing."
)

_FIT_DESCRIPTION = (
    "The embedding-fit parameters: learning rate, exaggeration schedule and momentum."
)

_MAPPING_DESCRIPTION = (
    "The parameters for mapping new points into the fitted embedding: "
    "neighbor count, iterations, learning rate, exaggeration, momentum "
    "and chunk size."
)


@final
@register_feature
class GlobalTSNE:
    """Fit an openTSNE embedding on templates and map per-sequence data.

    Consumes a templates artifact (from ExtractTemplates, GlobalScaler, or
    any feature producing templates). Produces an embedding model bundle
    and template coordinates. It is the embedding stage of a behavioral map
    that follows the approach of Berman et al. (2014), MotionMapper, and maps
    every row into the fitted embedding as a new point. With ``map_rows`` off it
    fits and saves the embedding, and each entry's table is empty.

    The template coordinates in ``global_tsne_templates.npz`` are in the frame
    that rows are mapped into, so the two can be drawn together. Versions before
    0.7 saved them in a frame shifted from it.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.global_tsne.GlobalTSNE.Params`.
    """

    category = "global"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    fits = True  # learns from its inputs, so a held-out group must stay out of its fit
    name: str = "global-tsne"
    # 0.7: every chunk is mapped into one frame, and the saved template
    # coordinates are in it. Under 0.6 the first chunk that an object mapped was
    # placed before openTSNE centered the embedding.
    # 0.6: ``n_jobs`` sets the optimization threads only and is no longer part
    # of the run id. The Annoy neighbor search builds with a fixed thread count,
    # where under 0.5 it took ``n_jobs`` and so mapped each count differently.
    version: str = "0.7"
    parallelizable = False
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # Apply maps the template columns to two coordinates and keeps every other
    # column. Templates sampled from the same input contain its numeric payload
    # columns, which leaves the identity and bookkeeping ones.
    requires: ClassVar[tuple[Requirement, ...]] = (Payload(),)
    provides: ClassVar[Provides] = Provides(
        adds=(Column("tsne_x"), Column("tsne_y")), conditional=NON_PAYLOAD_KEPT
    )
    empty_output_when: ClassVar[ParamIs] = ParamIs("map_rows", negated=True)
    ModelArtifact = TSNEModelArtifact
    TSNECoordsArtifact = TSNECoordsArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "any"

    class Params(GlobalModelParams[TSNEModelArtifact]):
        """Global t-SNE parameters."""

        focus_parameters: ClassVar[tuple[str, ...]] = ("perplexity",)

        model: Annotated[
            TSNEModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = None
        random_state: Annotated[
            int, Declared(_RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        perplexity: Annotated[
            int,
            Declared(_PERPLEXITY_DESCRIPTION, descriptive_name="Perplexity of t-SNE"),
        ] = Field(default=50, ge=1)
        knn_method: Annotated[
            str,
            Declared(
                _KNN_METHOD_DESCRIPTION,
                examples=["annoy", "faiss", "faiss-gpu"],
                descriptive_name="Nearest-neighbor search method",
            ),
        ] = "annoy"
        n_jobs: Annotated[
            int,
            HASH_EXCLUDE,
            Declared(_N_JOBS_DESCRIPTION, descriptive_name="Number of CPU threads"),
        ] = Field(default=8, ge=1)
        fit: Annotated[
            TSNEFitConfig,
            Declared(_FIT_DESCRIPTION, descriptive_name="Embedding fit settings"),
        ] = Field(default_factory=TSNEFitConfig)
        mapping: Annotated[
            TSNEMapConfig,
            Declared(
                _MAPPING_DESCRIPTION, descriptive_name="New point mapping settings"
            ),
        ] = Field(default_factory=TSNEMapConfig)
        map_rows: Annotated[
            bool,
            Declared(_MAP_ROWS_DESCRIPTION, descriptive_name="Map every row"),
        ] = True

        @model_validator(mode="after")
        def _a_model_maps(self) -> Self:
            if self.model is not None and not self.map_rows:
                msg = (
                    "map_rows=False with a model fits nothing and maps no row. "
                    "Set map_rows to true, or give templates to fit on."
                )
                raise ValueError(msg)
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less the settings a run leaves unused.

            ``map_rows`` enters only when it is off. A run that maps no row reads
            no ``mapping`` setting, so those are left out of its run id.

            Returns:
                The fields that enter the run id.
            """
            dumped = self.drop_at_default(super().identity_dump(), ("map_rows",))
            if not self.map_rows:
                del dumped["mapping"]
            return dumped

    def __init__(
        self,
        inputs: GlobalTSNE.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None

        self._feature_columns: list[str] | None = None
        self._embedding: TSNEEmbedding | None = None
        self._templates: np.ndarray | None = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._feature_columns = None
        self._embedding = None
        self._templates = None

        # Check for cached model
        cached_path = run_root / "embedding.joblib"
        if cached_path.exists():
            bundle: TSNEModelBundle = TSNEModelArtifact().from_path(cached_path)
            self._embedding = bundle["embedding"]
            _prepare_grid(self._embedding)
            self._feature_columns = bundle["feature_columns"]
            return True

        # Load pre-fitted model from artifact_paths
        if self.params.model is not None:
            path = named_model_file(self.name, self.params.model, artifact_paths)
            bundle = self.params.model.from_path(path)
            self._embedding = bundle["embedding"]
            _prepare_grid(self._embedding)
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
            msg = "[global-tsne] No templates loaded. Check load_state."
            raise RuntimeError(msg)

        # Fitted on the rows that apply maps, the finite ones.
        templates = self._templates.astype(np.float32, copy=False)
        templates = templates[finite_rows(templates)]

        perplexity = self.params.perplexity
        knn_method = self.params.knn_method.lower()
        k_neighbors = min(3 * perplexity, templates.shape[0] - 1)
        if knn_method in ("faiss", "faiss-gpu"):
            use_gpu = knn_method == "faiss-gpu"
            faiss_knn = _FaissKNNIndex(templates, k_neighbors, use_gpu=use_gpu)
            aff = affinity.PerplexityBasedNN(
                knn_index=faiss_knn,
                perplexity=perplexity,
                n_jobs=self.params.n_jobs,
            )
        else:
            annoy_knn = nearest_neighbors.Annoy(
                templates,
                k_neighbors,
                metric="euclidean",
                n_jobs=ANNOY_BUILD_THREADS,
                random_state=self.params.random_state,
            )
            aff = affinity.PerplexityBasedNN(
                knn_index=annoy_knn,
                perplexity=perplexity,
                n_jobs=self.params.n_jobs,
            )

        init = initialization.pca(templates, random_state=self.params.random_state)
        embedding = TSNEEmbedding(
            init,
            aff,
            learning_rate=self.params.fit.learning_rate,
            negative_gradient_method="fft",
            n_jobs=self.params.n_jobs,
            random_state=self.params.random_state,
        )
        embedding.optimize(
            n_iter=self.params.fit.exaggeration_iters,
            exaggeration=self.params.fit.exaggeration,
            momentum=self.params.fit.exaggeration_momentum,
            inplace=True,
            verbose=False,
        )
        embedding.optimize(
            n_iter=self.params.fit.iters,
            momentum=self.params.fit.momentum,
            inplace=True,
            verbose=False,
        )
        _prepare_grid(embedding)

        self._embedding = embedding
        self._templates = None  # free memory

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._embedding is None or self._feature_columns is None:
            msg = "[global-tsne] Not fitted. Call fit() or load_state() first."
            raise RuntimeError(msg)
        if not self.params.map_rows:
            return pd.DataFrame()

        ensure_columns(df, self._feature_columns)
        features = df[self._feature_columns].to_numpy(dtype=np.float32, copy=False)

        valid_mask = finite_rows(features)
        valid_features = features[valid_mask]

        coords = np.full((features.shape[0], 2), np.nan, dtype=np.float32)
        if valid_features.shape[0] > 0:
            chunk_size = self.params.mapping.chunk_size
            valid_coords = np.empty((valid_features.shape[0], 2), dtype=np.float32)
            for start in range(0, valid_features.shape[0], chunk_size):
                end = min(start + chunk_size, valid_features.shape[0])
                valid_coords[start:end] = self._map_chunk(valid_features[start:end])
            coords[valid_mask] = valid_coords

        meta_cols = sorted(set(df.columns) - set(self._feature_columns))
        out = df[meta_cols].copy()
        out["tsne_x"] = coords[:, 0]
        out["tsne_y"] = coords[:, 1]
        return out

    def _map_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Map a chunk of feature vectors to t-SNE coordinates."""
        assert self._embedding is not None
        partial_embedding = self._embedding.prepare_partial(
            chunk,
            initialization="median",
            k=self.params.mapping.k,
            perplexity=self.params.perplexity,
        )
        partial_embedding.optimize(
            n_iter=self.params.mapping.iters,
            learning_rate=self.params.mapping.learning_rate,
            exaggeration=self.params.mapping.exaggeration,
            momentum=self.params.mapping.momentum,
            inplace=True,
            verbose=False,
        )
        coords = np.asarray(partial_embedding, dtype=np.float32).copy()
        del partial_embedding
        gc.collect()
        return coords

    def save_state(self, run_root: Path) -> None:
        if self._embedding is None or self._feature_columns is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        bundle: TSNEModelBundle = {
            "embedding": self._embedding,
            "feature_columns": self._feature_columns,
            "version": self.version,
        }

        # Save template coordinates for visualization
        coords = np.asarray(self._embedding)
        atomic_savez(run_root / "global_tsne_templates.npz", Y=coords)

        # The embedding goes last: its presence is what ``load_state`` tests for.
        write_bundle(run_root / "embedding.joblib", bundle)
