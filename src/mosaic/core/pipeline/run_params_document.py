"""A feature run's ``params.json``: its name, the tolerant reader and the scope cells.

This leaf imports pydantic, the standard library and :mod:`mosaic.core.narrowing`
only, so that the commit can merge the asked scope of a run (``run_params_sidecar``)
without importing the inventory, which imports the index writers.

:func:`read_document_tolerantly` is the one way a run's document is read:
:func:`~mosaic.core.pipeline.inventory.params.parse_run_params` reads the whole
document with it, and :func:`read_asked_scope` reads the scope cells with it, so the
file and the merge agree on what a document asked for and on which damage they
tolerate. :class:`ScopeCells` is the part of the ``_scope`` block both read.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)

__all__ = [
    "JSON_DOCUMENT",
    "RUN_PARAMS_NAME",
    "AskedScope",
    "ScopeCells",
    "read_asked_scope",
    "read_document_tolerantly",
]

RUN_PARAMS_NAME: Final = "params.json"
"""The provenance document ``run_feature`` writes in each feature run root."""


JSON_DOCUMENT: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
"""Parses the sidecar into a fully-typed JSON tree.

``json.loads`` returns ``Any``, and narrowing that with ``isinstance`` yields a
container whose members stay unknown however it is annotated afterwards -- so
every read off it spreads the unknown outward. Typing the document once at the
boundary is what makes the walk below ordinary typed code.
"""


def _without(
    value: JsonValue, location: tuple[int | str, ...]
) -> tuple[JsonValue, bool]:
    """*value* with the deepest element *location* addresses removed.

    Pure rather than a mutating walk: the caller re-validates the result, and a
    rebuilt tree is easier to reason about than a document edited underneath a
    model that already rejected it.

    **Deepest, not outermost.** A location of ``("_scope", "compositions")``
    costs that one key and leaves the entries beside it readable; a location of
    ``("_resolved", 3, ...)`` costs entry 3, where dropping ``_resolved`` whole
    would make the run look dependency-free -- the reading that moves an artifact
    under a lineage it never had. A step the document does not have stops the
    descent, and the last step that resolved is the one removed.

    Returns:
        ``(rebuilt, changed)``. ``changed`` is ``False`` when the location
        addresses nothing, which is how the caller knows to stop rather than loop.
    """
    if not location:
        return value, False
    key, rest = location[0], location[1:]
    if isinstance(value, dict):
        if not isinstance(key, str) or key not in value:
            return value, False
        if rest:
            inner, changed = _without(value[key], rest)
            if changed:
                return {**value, key: inner}, True
        return {k: v for k, v in value.items() if k != key}, True
    if isinstance(value, list):
        if not isinstance(key, int) or not 0 <= key < len(value):
            return value, False
        if rest:
            inner, changed = _without(value[key], rest)
            if changed:
                return [*value[:key], inner, *value[key + 1 :]], True
        return [item for position, item in enumerate(value) if position != key], True
    return value, False


def _without_unreadable(
    document: JsonValue, error: ValidationError
) -> tuple[JsonValue, bool]:
    """*document* with every block the errors blame removed.

    Driven by pydantic's own error locations rather than a hand-written table of
    which key should hold what. A table is a second statement of the schema and
    drifts from the fields silently: a field renamed later would keep passing the
    table check and quietly stop being protected.
    """
    current: JsonValue = document
    dropped = False
    for entry in error.errors():
        current, changed = _without(current, entry["loc"])
        dropped = dropped or changed
    return current, dropped


def read_document_tolerantly[Model: BaseModel](
    model: type[Model], text: str
) -> tuple[Model | None, str]:
    """Read the JSON object in *text* as *model*, dropping the blocks it cannot read.

    A block the model rejects is dropped and the rest is read, because the walks that
    read a run's document only ever looked at parts of it and tolerated junk
    elsewhere. Validating strictly would have silently emptied them on such a file.
    Never raises.

    Args:
        model: The pydantic model of the document.
        text: The text of the file.

    Returns:
        ``(read, "")``, or ``(None, reason)`` for a text that is not a JSON object or
        that no block drop makes readable.
    """
    try:
        document: JsonValue = JSON_DOCUMENT.validate_json(text)
    except ValidationError as exc:
        return None, str(exc)
    if not isinstance(document, dict):
        return None, "document is not a JSON object"
    # Bounded by the work done per pass: every iteration removes at least one
    # piece or stops, so this cannot spin on a document that keeps failing.
    while True:
        try:
            return model.model_validate(document), ""
        except ValidationError as exc:
            document, dropped = _without_unreadable(document, exc)
            if not dropped:
                return None, str(exc)


class ScopeCells(BaseModel):
    """The cells of a run's ``_scope`` block that say which entries it asked for.

    ``entries`` is the scope of the latest invocation. ``asked`` is the union of
    the resolved entries of every invocation of the run, and ``None`` in a file
    written before the key existed. ``asked_all`` records that an invocation of
    a scope-free run asked for every entry of the dataset, including entries
    added later.
    """

    model_config = ConfigDict(extra="ignore")

    entries: list[list[str]] = Field(default_factory=list)
    asked: list[list[str]] | None = None
    asked_all: bool = False

    def entry_scope(self) -> set[tuple[str, str]]:
        """The ``(group, sequence)`` pairs the latest invocation's scope covered."""
        return _pairs(self.entries)

    def asked_scope(self) -> set[tuple[str, str]]:
        """The ``(group, sequence)`` pairs every invocation of the run asked for.

        A file written before ``asked`` existed returns :meth:`entry_scope`, the
        latest invocation's scope.
        """
        if self.asked is None:
            return self.entry_scope()
        return _pairs(self.asked)


def _pairs(entries: Iterable[Sequence[str]]) -> set[tuple[str, str]]:
    """The ``(group, sequence)`` pairs of *entries*, skipping malformed ones."""
    return {(pair[0], pair[1]) for pair in entries if len(pair) == 2}


class _ScopeDocument(BaseModel):
    """The one block of a run's document that :func:`read_asked_scope` reads."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    scope: ScopeCells = Field(default_factory=ScopeCells, alias="_scope")


@dataclass(frozen=True, slots=True)
class AskedScope:
    """What a document says its invocations asked for.

    Attributes:
        entries: The ``(group, sequence)`` pairs asked for.
        every_entry: Whether an invocation of a scope-free run asked for every
            entry of the dataset (``_scope.asked_all``).
    """

    entries: frozenset[tuple[str, str]]
    every_entry: bool


def read_asked_scope(text: str) -> AskedScope:
    """The scope that the document in *text* records. Never raises.

    Read as every reader reads a run's document (:func:`read_document_tolerantly`).
    A text that does not read asked for nothing.
    """
    read, _ = read_document_tolerantly(_ScopeDocument, text)
    if read is None:
        return AskedScope(frozenset(), False)
    return AskedScope(frozenset(read.scope.asked_scope()), read.scope.asked_all)
