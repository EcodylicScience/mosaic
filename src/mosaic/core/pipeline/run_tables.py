"""The parquet tables a feature's run root holds, and the rule for naming them.

A feature declares ``run_tables: ClassVar[tuple[str, ...]]`` beside
``report_file``: the files, each one path component under the run root, that its
``save_state`` writes through ``write_parquet_atomic``. The declaration is outside
the protocol and outside the run id, so ``compute_run_id`` reads neither.

:func:`run_table_name_problems` is the one naming rule. The declaration of a
definition and the conformance test of the registered features both read it.

The module imports the standard library, :mod:`~mosaic.core.pipeline.run_errors`
and :mod:`~mosaic.core.pipeline.error_kind` at module scope, and the engine's
file names inside the function that needs them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

from .error_kind import ClassifiedError, ErrorKind
from .run_errors import RunError, list_names

if TYPE_CHECKING:
    from pathlib import Path

    from mosaic.core.json_value import JsonValue

    from .types import Feature

__all__ = [
    "RunTablesMissing",
    "check_run_tables",
    "declared_run_tables",
    "run_table_name_problems",
]

_RUN_TABLE_SUFFIX: Final = ".parquet"
"""What every declared table name ends in."""

_SEPARATORS: Final = ("/", "\\", "\0")


class RunTablesMissing(RunError, ClassifiedError, FileNotFoundError):
    """A table that a fit declares is absent from its run root.

    Attributes:
        tables: The declared file names that the run root lacks.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(
        self,
        message: str,
        *,
        feature: str,
        run_id: str | None,
        tables: Sequence[str],
    ) -> None:
        super().__init__(message, feature=feature, run_id=run_id)
        self.tables: tuple[str, ...] = tuple(tables)

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the feature and run, and the declared tables the root lacks."""
        detail = super().error_detail()
        detail["tables"] = list(self.tables)
        return detail


def declared_run_tables(feature_or_class: object) -> tuple[str, ...]:
    """Return the run tables a feature class or instance declares.

    The answer is ``()`` for a feature that declares none, and for one whose
    ``run_tables`` is not a tuple of text, which :func:`run_table_name_problems`
    reports where a declaration is checked.
    """
    from mosaic.core.narrowing import is_object_tuple

    declared: object = getattr(feature_or_class, "run_tables", ())
    if not is_object_tuple(declared):
        return ()
    names: list[str] = []
    for name in declared:
        if not isinstance(name, str):
            return ()
        names.append(name)
    return tuple(names)


def check_run_tables(feature: Feature, root: Path, run_id: str) -> None:
    """Refuse a run root that lacks a table its feature declares.

    The engine calls it where a run's state is a fit of this run: after the fit
    saves its state, and after a load from a root holding ``fit_scope.json``. A
    feature that declares no table returns without a read.

    Args:
        feature: The feature whose ``run_tables`` are checked.
        root: The run root that holds the fit.
        run_id: The run, named in the refusal.

    Raises:
        RunTablesMissing: A declared table is not a file under *root*. It names
            the feature's storage, the run and every table that is absent.
    """
    declared = declared_run_tables(feature)
    missing = [name for name in declared if not (root / name).is_file()]
    if not missing:
        return
    from .storage_names import derive_storage_name

    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    msg = (
        f"run {run_id} of {storage} lacks {list_names(missing)}, which the feature "
        "declares in its run root, so no entry is applied"
    )
    raise RunTablesMissing(msg, feature=storage, run_id=run_id, tables=missing)


def run_table_name_problems(names: Iterable[object], *, report_file: str) -> list[str]:
    """Return one problem for each declared table name that breaks the naming rule.

    A name is text, one path component (no ``/``, ``\\`` or NUL, and neither ``.``
    nor ``..``), ends in ``.parquet``, appears once, and is neither
    *report_file* nor a file the engine writes in a run root.

    Args:
        names: The declared names, in declaration order.
        report_file: The feature's ``report_file``, or ``""`` when it has none.

    Returns:
        The problems in the order of the names, empty when the names are valid.
    """
    from .fit_scope import RUN_BOOKKEEPING

    problems: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            problems.append(f"run table {name!r} is not text")
        elif name in (".", "..") or any(mark in name for mark in _SEPARATORS):
            problems.append(f"run table {name!r} is not one path component")
        elif report_file and name == report_file:
            problems.append(f"run table {name!r} is the report_file")
        elif name in RUN_BOOKKEEPING:
            problems.append(f"run table {name!r} is a file the engine writes")
        elif not name.endswith(_RUN_TABLE_SUFFIX):
            problems.append(f"run table {name!r} does not end in {_RUN_TABLE_SUFFIX}")
        elif name in seen:
            problems.append(f"run table {name!r} is declared more than once")
        else:
            seen.add(name)
    return problems
