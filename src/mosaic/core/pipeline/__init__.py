"""Computation pipeline for Dataset: feature runs, frame extraction.

This file binds every public name on access. Python executes it before any
``mosaic.core.pipeline.*`` submodule, and every consumer of a leaf below pays
for each name bound at module scope. The modules that define these names import
pandas, and the media op modules import cv2 and av.
``tests/meta/test_pipeline_lazy_exports.py`` checks that importing the package
loads none of them.

Each name is also declared under ``TYPE_CHECKING`` for type checkers and editors.

The media ops register when their modules are imported. This file imports none
of those modules. :func:`~mosaic.core.pipeline.ops.registered_op` and
``mosaic.tracking.register_ops`` import them through
:func:`~mosaic.core.pipeline.ops.ensure_core_ops_registered`, and
:func:`~mosaic.core.pipeline.dataset_indexes.reconcilable_index` imports the
modules that register the core indexes.
"""

from typing import TYPE_CHECKING, Final

from mosaic.lazy_exports import lazy_export

if TYPE_CHECKING:
    from .._uncovered_labels import UncoveredRowsWarning as UncoveredRowsWarning
    from .index import (
        FeatureIndexRow as FeatureIndexRow,
        feature_index_path as feature_index_path,
        feature_run_root as feature_run_root,
        latest_feature_run_root as latest_feature_run_root,
        list_feature_runs as list_feature_runs,
    )
    from .converted_table import (
        ConvertedOnRead as ConvertedOnRead,
        SourceReadFailed as SourceReadFailed,
    )
    from .index_csv import IndexCSV as IndexCSV
    from .input_join import InputJoin as InputJoin
    from .loading import (
        alignment_verdict as alignment_verdict,
        entity_level_of as entity_level_of,
    )
    from .manifest import (
        FileSpecs as FileSpecs,
        FilterFactory as FilterFactory,
        Manifest as Manifest,
        ManifestEntry as ManifestEntry,
        build_manifest as build_manifest,
        iter_manifest as iter_manifest,
    )
    from .pipeline import (
        CallbackStep as CallbackStep,
        FeatureStep as FeatureStep,
        Pipeline as Pipeline,
    )
    from .run import (
        LabelsLeftOutWarning as LabelsLeftOutWarning,
        RowsUnmatchedWarning as RowsUnmatchedWarning,
        load_values as load_values,
    )
    from .run_matrix import (
        RunMatrix as RunMatrix,
        RunRead as RunRead,
        load_run_matrix as load_run_matrix,
        plan_run_read as plan_run_read,
        read_run as read_run,
    )
    from .run_summary import (
        RunSummary as RunSummary,
        RunSummaryWire as RunSummaryWire,
        summarize_run as summarize_run,
    )
    from .run_tables import (
        declared_run_tables as declared_run_tables,
        declared_tables_of_run as declared_tables_of_run,
        load_run_table as load_run_table,
    )
    from .stored_table import StoredTable as StoredTable
    from .table_reference import TableReference as TableReference
    from .types import (
        DefinitionModel as DefinitionModel,
        Feature as Feature,
        Inputs as Inputs,
        InputsLike as InputsLike,
        Result as Result,
    )
    from .values import (
        ValuesPlan as ValuesPlan,
        ValuesPlanRefused as ValuesPlanRefused,
        iter_values as iter_values,
        plan_values as plan_values,
    )
    from .viz import (
        show_pipeline_diagram as show_pipeline_diagram,
        show_pipeline_tree as show_pipeline_tree,
    )
    from .writers import (
        trim_feature_output as trim_feature_output,
        write_output as write_output,
    )

_MODULE_OF: Final[dict[str, str]] = {
    "FeatureIndexRow": ".index",
    "feature_index_path": ".index",
    "feature_run_root": ".index",
    "latest_feature_run_root": ".index",
    "list_feature_runs": ".index",
    "IndexCSV": ".index_csv",
    "InputJoin": ".input_join",
    "alignment_verdict": ".loading",
    "entity_level_of": ".loading",
    "FileSpecs": ".manifest",
    "FilterFactory": ".manifest",
    "Manifest": ".manifest",
    "ManifestEntry": ".manifest",
    "build_manifest": ".manifest",
    "iter_manifest": ".manifest",
    "CallbackStep": ".pipeline",
    "FeatureStep": ".pipeline",
    "Pipeline": ".pipeline",
    "LabelsLeftOutWarning": ".run",
    "RowsUnmatchedWarning": ".run",
    "load_values": ".run",
    "UncoveredRowsWarning": ".._uncovered_labels",
    "ValuesPlan": ".values",
    "ValuesPlanRefused": ".values",
    "iter_values": ".values",
    "plan_values": ".values",
    "RunMatrix": ".run_matrix",
    "RunRead": ".run_matrix",
    "load_run_matrix": ".run_matrix",
    "plan_run_read": ".run_matrix",
    "read_run": ".run_matrix",
    "RunSummary": ".run_summary",
    "RunSummaryWire": ".run_summary",
    "summarize_run": ".run_summary",
    "declared_run_tables": ".run_tables",
    "declared_tables_of_run": ".run_tables",
    "load_run_table": ".run_tables",
    "StoredTable": ".stored_table",
    "ConvertedOnRead": ".converted_table",
    "SourceReadFailed": ".converted_table",
    "TableReference": ".table_reference",
    "DefinitionModel": ".types",
    "Feature": ".types",
    "Inputs": ".types",
    "InputsLike": ".types",
    "Result": ".types",
    "show_pipeline_diagram": ".viz",
    "show_pipeline_tree": ".viz",
    "trim_feature_output": ".writers",
    "write_output": ".writers",
}
"""The submodule that defines each public name."""


def __getattr__(name: str) -> object:
    """Import the submodule that defines *name* on first access."""
    return lazy_export(__name__, _MODULE_OF, name)


__all__ = [
    "entity_level_of",
    "alignment_verdict",
    "CallbackStep",
    "DefinitionModel",
    "Feature",
    "FeatureIndexRow",
    "FeatureStep",
    "FileSpecs",
    "FilterFactory",
    "IndexCSV",
    "InputJoin",
    "Inputs",
    "InputsLike",
    "LabelsLeftOutWarning",
    "Manifest",
    "ManifestEntry",
    "Pipeline",
    "Result",
    "RunMatrix",
    "RunRead",
    "RunSummary",
    "RunSummaryWire",
    "RowsUnmatchedWarning",
    "StoredTable",
    "ConvertedOnRead",
    "SourceReadFailed",
    "TableReference",
    "UncoveredRowsWarning",
    "build_manifest",
    "declared_run_tables",
    "declared_tables_of_run",
    "feature_index_path",
    "feature_run_root",
    "iter_manifest",
    "latest_feature_run_root",
    "list_feature_runs",
    "load_run_matrix",
    "load_run_table",
    "load_values",
    "ValuesPlan",
    "ValuesPlanRefused",
    "iter_values",
    "plan_values",
    "plan_run_read",
    "read_run",
    "show_pipeline_diagram",
    "show_pipeline_tree",
    "summarize_run",
    "trim_feature_output",
    "write_output",
]
