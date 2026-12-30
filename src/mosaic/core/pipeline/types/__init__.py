"""The feature protocol's types, bound on access.

Python executes this file before any ``mosaic.core.pipeline.types.*`` submodule,
so a consumer of ``types.results`` or ``types.feature`` would pay for every name
bound at module scope here, and the artifact and loader modules import pandas
and joblib. ``tests/meta/test_params_cheap_import.py`` checks that the leaf
modules load neither.

Each name is also declared under ``TYPE_CHECKING`` for type checkers and editors.
"""

from typing import TYPE_CHECKING, Final

from mosaic.lazy_exports import lazy_export

if TYPE_CHECKING:
    from mosaic.core.json_value import (
        JsonValue as JsonValue,
    )
    from mosaic.core.pipeline._loaders import (
        JoblibLoadSpec as JoblibLoadSpec,
        LoadSpec as LoadSpec,
        NpzLoadSpec as NpzLoadSpec,
        ParquetLoadSpec as ParquetLoadSpec,
        load_from_spec as load_from_spec,
    )
    from mosaic.core.pipeline.types.artifacts import (
        TEMPLATES_ARTIFACT_NAME as TEMPLATES_ARTIFACT_NAME,
        ArtifactSpec as ArtifactSpec,
        FeatureLabelsSource as FeatureLabelsSource,
        JoblibArtifact as JoblibArtifact,
        LabeledTemplatesRef as LabeledTemplatesRef,
        NpzArtifact as NpzArtifact,
        ParquetArtifact as ParquetArtifact,
        TemplatesRef as TemplatesRef,
    )
    from mosaic.core.pipeline.types.data_config import (
        BOOKKEEPING_COLS as BOOKKEEPING_COLS,
        COLUMNS as COLUMNS,
        ID_COLS as ID_COLS,
        META_COLS as META_COLS,
        NON_PAYLOAD_COLS as NON_PAYLOAD_COLS,
        PAIR_COLS as PAIR_COLS,
        POSE_CONFIG_DESCRIPTION as POSE_CONFIG_DESCRIPTION,
        Columns as Columns,
        PoseConfig as PoseConfig,
        resolve_order_col as resolve_order_col,
    )
    from mosaic.core.pipeline.types.feature import (
        AppliesViews as AppliesViews,
        ClosesResources as ClosesResources,
        DependencyLookup as DependencyLookup,
        Feature as Feature,
        InputStream as InputStream,
        ReadsSeriesContext as ReadsSeriesContext,
        SeriesContext as SeriesContext,
        SeriesWalk as SeriesWalk,
        SeriesWindow as SeriesWindow,
        path_lookup as path_lookup,
    )
    from mosaic.core.pipeline.types.inputs import (
        InputItem as InputItem,
        InputRequire as InputRequire,
        Inputs as Inputs,
        InputsLike as InputsLike,
        TrackInput as TrackInput,
        TrackInputs as TrackInputs,
        TrackLike as TrackLike,
    )
    from mosaic.core.pipeline.label_series import (
        LabelRevisionRef as LabelRevisionRef,
    )
    from mosaic.core.pipeline.types.labels import (
        GroundTruthLabelsSource as GroundTruthLabelsSource,
        LabelsSource as LabelsSource,
        LabelsSourceSpec as LabelsSourceSpec,
    )
    from mosaic.core.pipeline.types.params import (
        GlobalModelParams as GlobalModelParams,
    )
    from mosaic.core.pipeline.types.results import (
        BodyLengthResult as BodyLengthResult,
        BodyScaleResult as BodyScaleResult,
        DefinitionModel as DefinitionModel,
        NNResult as NNResult,
        Result as Result,
        ResultColumn as ResultColumn,
        TracksColumn as TracksColumn,
    )
    from mosaic.core.pipeline.types.views import (
        CameraViews as CameraViews,
    )

_MODULE_OF: Final[dict[str, str]] = {
    "JsonValue": "mosaic.core.json_value",
    "JoblibLoadSpec": "mosaic.core.pipeline._loaders",
    "LoadSpec": "mosaic.core.pipeline._loaders",
    "NpzLoadSpec": "mosaic.core.pipeline._loaders",
    "ParquetLoadSpec": "mosaic.core.pipeline._loaders",
    "load_from_spec": "mosaic.core.pipeline._loaders",
    "TEMPLATES_ARTIFACT_NAME": "mosaic.core.pipeline.types.artifacts",
    "ArtifactSpec": "mosaic.core.pipeline.types.artifacts",
    "FeatureLabelsSource": "mosaic.core.pipeline.types.artifacts",
    "JoblibArtifact": "mosaic.core.pipeline.types.artifacts",
    "LabeledTemplatesRef": "mosaic.core.pipeline.types.artifacts",
    "NpzArtifact": "mosaic.core.pipeline.types.artifacts",
    "ParquetArtifact": "mosaic.core.pipeline.types.artifacts",
    "TemplatesRef": "mosaic.core.pipeline.types.artifacts",
    "BOOKKEEPING_COLS": "mosaic.core.pipeline.types.data_config",
    "COLUMNS": "mosaic.core.pipeline.types.data_config",
    "ID_COLS": "mosaic.core.pipeline.types.data_config",
    "META_COLS": "mosaic.core.pipeline.types.data_config",
    "NON_PAYLOAD_COLS": "mosaic.core.pipeline.types.data_config",
    "PAIR_COLS": "mosaic.core.pipeline.types.data_config",
    "POSE_CONFIG_DESCRIPTION": "mosaic.core.pipeline.types.data_config",
    "Columns": "mosaic.core.pipeline.types.data_config",
    "PoseConfig": "mosaic.core.pipeline.types.data_config",
    "resolve_order_col": "mosaic.core.pipeline.types.data_config",
    "AppliesViews": "mosaic.core.pipeline.types.feature",
    "ClosesResources": "mosaic.core.pipeline.types.feature",
    "DependencyLookup": "mosaic.core.pipeline.types.feature",
    "Feature": "mosaic.core.pipeline.types.feature",
    "InputStream": "mosaic.core.pipeline.types.feature",
    "ReadsSeriesContext": "mosaic.core.pipeline.types.feature",
    "SeriesContext": "mosaic.core.pipeline.types.feature",
    "SeriesWalk": "mosaic.core.pipeline.types.feature",
    "SeriesWindow": "mosaic.core.pipeline.types.feature",
    "path_lookup": "mosaic.core.pipeline.types.feature",
    "InputItem": "mosaic.core.pipeline.types.inputs",
    "InputRequire": "mosaic.core.pipeline.types.inputs",
    "Inputs": "mosaic.core.pipeline.types.inputs",
    "InputsLike": "mosaic.core.pipeline.types.inputs",
    "TrackInput": "mosaic.core.pipeline.types.inputs",
    "TrackInputs": "mosaic.core.pipeline.types.inputs",
    "TrackLike": "mosaic.core.pipeline.types.inputs",
    "LabelRevisionRef": "mosaic.core.pipeline.label_series",
    "GroundTruthLabelsSource": "mosaic.core.pipeline.types.labels",
    "LabelsSource": "mosaic.core.pipeline.types.labels",
    "LabelsSourceSpec": "mosaic.core.pipeline.types.labels",
    "GlobalModelParams": "mosaic.core.pipeline.types.params",
    "BodyLengthResult": "mosaic.core.pipeline.types.results",
    "BodyScaleResult": "mosaic.core.pipeline.types.results",
    "DefinitionModel": "mosaic.core.pipeline.types.results",
    "NNResult": "mosaic.core.pipeline.types.results",
    "Result": "mosaic.core.pipeline.types.results",
    "ResultColumn": "mosaic.core.pipeline.types.results",
    "TracksColumn": "mosaic.core.pipeline.types.results",
    "CameraViews": "mosaic.core.pipeline.types.views",
}
"""The module that defines each public name."""


def __getattr__(name: str) -> object:
    """Import the module that defines *name* on first access."""
    return lazy_export(__name__, _MODULE_OF, name)


__all__ = [
    "AppliesViews",
    "ArtifactSpec",
    "BOOKKEEPING_COLS",
    "BodyLengthResult",
    "BodyScaleResult",
    "COLUMNS",
    "CameraViews",
    "ClosesResources",
    "Columns",
    "DefinitionModel",
    "DependencyLookup",
    "Feature",
    "FeatureLabelsSource",
    "GlobalModelParams",
    "GroundTruthLabelsSource",
    "ID_COLS",
    "InputStream",
    "InputItem",
    "InputRequire",
    "Inputs",
    "JsonValue",
    "InputsLike",
    "JoblibArtifact",
    "JoblibLoadSpec",
    "LabelRevisionRef",
    "LabeledTemplatesRef",
    "LabelsSource",
    "LabelsSourceSpec",
    "LoadSpec",
    "META_COLS",
    "NNResult",
    "NON_PAYLOAD_COLS",
    "NpzArtifact",
    "NpzLoadSpec",
    "PAIR_COLS",
    "POSE_CONFIG_DESCRIPTION",
    "ParquetArtifact",
    "ParquetLoadSpec",
    "PoseConfig",
    "ReadsSeriesContext",
    "Result",
    "ResultColumn",
    "SeriesContext",
    "SeriesWalk",
    "SeriesWindow",
    "TrackInput",
    "TrackInputs",
    "TEMPLATES_ARTIFACT_NAME",
    "TemplatesRef",
    "TrackLike",
    "TracksColumn",
    "load_from_spec",
    "path_lookup",
    "resolve_order_col",
]
