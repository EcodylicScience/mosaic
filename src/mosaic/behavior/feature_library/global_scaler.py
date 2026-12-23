from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, ClassVar, TypedDict, final

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.preprocessing import StandardScaler

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.column_contract import (
    NON_PAYLOAD_KEPT,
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
    ParquetArtifact,
    ParquetLoadSpec,
    Result,
    TemplatesRef,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared

from .helpers import ensure_columns, feature_columns, write_bundle
from .named_model import named_model_file
from .registry import register_feature
from mosaic.core.pipeline.writers import write_parquet_atomic

_TEMPLATES_DESCRIPTION = (
    "The templates artifact to fit the scaler on. Mutually exclusive with model."
)

_MODEL_DESCRIPTION = (
    "A pre-fitted scaler model artifact to load, skipping the fit. Mutually "
    "exclusive with templates."
)


def _scaled_dtype(source: np.dtype[np.generic]) -> np.dtype[np.generic]:
    """The dtype a column scaled from *source* is written in.

    A floating column keeps its width. Any other column scales to float64,
    which an integer column cannot hold.
    """
    return source if np.issubdtype(source, np.floating) else np.dtype(np.float64)


def _scaled_frame(
    scaled: np.ndarray,
    columns: Sequence[str],
    dtypes: Sequence[np.dtype[np.generic]],
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """*scaled* as a frame whose each column is cast to the width of its source."""
    return pd.DataFrame(
        {
            column: scaled[:, position].astype(_scaled_dtype(dtype))
            for position, (column, dtype) in enumerate(zip(columns, dtypes))
        },
        index=index,
    )


class ScalerModelBundle(TypedDict):
    scaler: StandardScaler
    feature_columns: list[str]
    version: str


class ScalerModelArtifact(JoblibArtifact[ScalerModelBundle]):
    """Fitted scaler model bundle (scaler.joblib)."""

    feature: str = "global-scaler"
    pattern: str = "scaler.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


class ScaledTemplatesArtifact(ParquetArtifact):
    """Scaled template vectors (scaled_templates.parquet)."""

    feature: str = "global-scaler"
    pattern: str = "scaled_templates.parquet"
    load: ParquetLoadSpec = Field(default_factory=ParquetLoadSpec)


@final
@register_feature
class GlobalScaler:
    """Fit a StandardScaler on templates and scale per-sequence data.

    Consumes a templates artifact (from ExtractTemplates or any feature
    producing templates.parquet). Produces a scaler model bundle and
    scaled templates. Each scaled column keeps the dtype of its input column, so
    float32 input stays float32 and a column of any other dtype is written as
    float64. In a behavioral map that follows the approach of Berman
    et al. (2014), MotionMapper, it puts the spectral features on a common scale
    before embedding and clustering.

    Where that approach normalizes each time point's spectrogram to sum to one,
    this feature fits a StandardScaler, which standardizes each column across
    the templates and leaves each time point's columns unnormalized.

    Apply returns its input with the template columns scaled and every other
    numeric payload column (:func:`feature_columns`) dropped. The identity and
    bookkeeping columns are kept. A step reading its output, such as an
    ``extract-templates`` over the scaled data, reads the scaled template
    columns alone.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.global_scaler.GlobalScaler.Params`.
    """

    category = "global"
    costly_fit = False  # cheap to refit, so a cleanup may remove a superseded run
    fits = True  # learns from its inputs, so a held-out group must stay out of its fit
    name = "global-scaler"
    # 0.2: the output keeps the identity and bookkeeping columns and the fitted
    # columns, and drops every other payload column.
    # 0.3: a templates ``frame_column`` becomes the templates' index.
    # 0.4: each scaled column keeps the floating dtype of its input column.
    # 0.5: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are kept unscaled beside ``fps``, where the output dropped them
    # as unfitted payload (``BOOKKEEPING_COLS``).
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    temporal_reach = 0  # standardizes each row by itself
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (Payload(),)
    # The templates decide the fitted columns, which a declaration cannot name.
    # Each is a payload column of the input under the same name. Validation reads
    # a family per payload column of the input, fitted or not.
    provides: ClassVar[Provides] = Provides(
        conditional=NON_PAYLOAD_KEPT, payload_families=True
    )
    ScalerModelArtifact = ScalerModelArtifact
    ScaledTemplatesArtifact = ScaledTemplatesArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "any"

    class Params(GlobalModelParams[ScalerModelArtifact]):
        templates: Annotated[
            TemplatesRef | None,
            Declared(_TEMPLATES_DESCRIPTION, descriptive_name="Templates to fit on"),
        ] = None
        model: Annotated[
            ScalerModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = Field(default_factory=ScalerModelArtifact)

    def __init__(
        self,
        inputs: GlobalScaler.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None

        self._feature_columns: list[str] | None = None
        self._scaler: StandardScaler | None = None
        self._scaled_templates: np.ndarray | None = None
        self._template_dtypes: list[np.dtype[np.generic]] | None = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._feature_columns = None
        self._scaler = None
        self._scaled_templates = None
        self._template_dtypes = None

        # Check for cached model
        cached_path = run_root / "scaler.joblib"
        if cached_path.exists():
            bundle: ScalerModelBundle = ScalerModelArtifact().from_path(cached_path)
            self._scaler = bundle["scaler"]
            self._feature_columns = bundle["feature_columns"]

            scaled_path = run_root / "scaled_templates.parquet"
            if scaled_path.exists():
                df = pd.read_parquet(scaled_path)
                self._scaled_templates = df.to_numpy(dtype=np.float64)

            return True

        # Load pre-fitted model from artifact_paths
        if self.params.model is not None:
            path = named_model_file(self.name, self.params.model, artifact_paths)
            bundle = self.params.model.from_path(path)
            self._scaler = bundle["scaler"]
            self._feature_columns = bundle["feature_columns"]
            return True

        # Load templates from artifact_paths
        if self.params.templates is not None and "templates" in artifact_paths:
            df = self.params.templates.from_path(artifact_paths["templates"])
            self._feature_columns = list(df.columns)
            self._template_dtypes = list(df.dtypes)
            self._scaled_templates = df.to_numpy(dtype=np.float64)
            # _scaled_templates temporarily holds raw templates until fit()
            return False

        return False

    def fit(self, inputs: InputStream) -> None:
        if self._scaled_templates is None:
            msg = "[global-scaler] No templates loaded. Check load_state."
            raise RuntimeError(msg)

        # _scaled_templates holds raw templates at this point
        raw_templates = self._scaled_templates
        scaler = StandardScaler()
        scaler.fit(raw_templates)
        self._scaler = scaler
        self._scaled_templates = scaler.transform(raw_templates)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._scaler is None or self._feature_columns is None:
            msg = "[global-scaler] Not fitted. Call fit() or load_state() first."
            raise RuntimeError(msg)

        ensure_columns(df, self._feature_columns)
        unfitted = sorted(set(feature_columns(df)) - set(self._feature_columns))
        result = df.drop(columns=unfitted)
        feature_data = df[self._feature_columns].to_numpy(dtype=np.float64)
        scaled = _scaled_frame(
            self._scaler.transform(feature_data),
            self._feature_columns,
            list(df[self._feature_columns].dtypes),
            index=df.index,
        )
        for column in self._feature_columns:
            result[column] = scaled[column]
        return result

    def save_state(self, run_root: Path) -> None:
        if self._scaler is None or self._feature_columns is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        bundle: ScalerModelBundle = {
            "scaler": self._scaler,
            "feature_columns": self._feature_columns,
            "version": self.version,
        }

        if self._scaled_templates is not None:
            dtypes = self._template_dtypes or [np.dtype(np.float64)] * len(
                self._feature_columns
            )
            df = _scaled_frame(self._scaled_templates, self._feature_columns, dtypes)
            _ = write_parquet_atomic(df, run_root / "scaled_templates.parquet")

        # The scaler goes last: its presence is what ``load_state`` tests for.
        write_bundle(run_root / "scaler.joblib", bundle)
