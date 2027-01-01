"""The project file: a whole dataset in one archive.

:mod:`~mosaic.core.project_file.documents` holds the documents that the file records,
and :mod:`~mosaic.core.project_file.path_table` the places in a dataset that hold a
path. :mod:`~mosaic.core.project_file.write` writes the archive, and
:mod:`~mosaic.core.project_file.read` unpacks it.

:func:`~mosaic.core.project_file.plan.plan_export` says what an export writes,
:func:`~mosaic.core.project_file.write.export_dataset` writes the file and
:func:`~mosaic.core.project_file.read.import_dataset` makes a dataset of one. This
file binds each name on access, so that a reader of the documents loads no dataset.
"""

from typing import TYPE_CHECKING, Final

from mosaic.lazy_exports import lazy_export

if TYPE_CHECKING:
    from mosaic.core.project_file.plan import (
        ExportPlan as ExportPlan,
        plan_export as plan_export,
    )
    from mosaic.core.project_file.read import (
        ImportResult as ImportResult,
        import_dataset as import_dataset,
    )
    from mosaic.core.project_file.write import (
        ExportResult as ExportResult,
        export_dataset as export_dataset,
    )

__all__ = [
    "ExportPlan",
    "ExportResult",
    "ImportResult",
    "export_dataset",
    "import_dataset",
    "plan_export",
]

_MODULE_OF: Final = {
    "ExportPlan": ".plan",
    "plan_export": ".plan",
    "ImportResult": ".read",
    "import_dataset": ".read",
    "ExportResult": ".write",
    "export_dataset": ".write",
}
"""The submodule that defines each public name."""


def __getattr__(name: str) -> object:
    """Import the submodule that defines *name* on first access."""
    return lazy_export(__name__, _MODULE_OF, name)
