"""One resolution of each labels source, for its lookup and its identity terms.

A feature's params name a labels source in each labels field, and ``load_values``
is handed sources of its own. Resolving a source reads the rows of its kind once,
and answers from that one selection the file of each entry (the lookup a reader
is handed), the recipe variants that enter ``_labels`` and the digest of the
authored files that enters ``_labels_content``. The terms of a run's identity and
the files its readers open therefore come from one read of the index, and an
import between two reads cannot make them disagree.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple, TypeGuard

import pandas as pd
from pydantic import BaseModel

from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.labels_content import authored_labels_digest
from mosaic.core.pipeline.labels_index import labels_rows, select_label_variant_rows
from mosaic.core.pipeline.types import DependencyLookup, Feature, LabelsSource

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "LabelsTerms",
    "ResolvedLabelsSource",
    "is_labels_source",
    "labels_kinds_read",
    "labels_sources",
    "labels_terms",
    "resolve_labels_source",
    "resolve_labels_sources",
    "resolve_run_labels",
]


@dataclass(frozen=True, eq=False)
class ResolvedLabelsSource:
    """What one labels source resolves to, from one selection of its kind's rows.

    The variants and the content digest are read at resolution. The lookup is
    built from the same selected rows the first time it is read, because it
    checks each row's file on disk, which a run's identity does not need.

    Attributes:
        field: The params field that holds the source.
        source: The source as declared.
        variants: The recipe variants that the source's rows name, or the pinned
            variant alone. Empty when every selected row is authored.
        content: The digest of the authored files among the selected rows, or
            ``None`` when none is authored or a variant is pinned.
        rows: The selected rows, one for each ``(group, sequence)``.
        dataset: The dataset that resolves each row's path.
    """

    field: str
    source: LabelsSource[str]
    variants: tuple[str, ...]
    content: str | None
    rows: pd.DataFrame
    dataset: Dataset

    @cached_property
    def lookup(self) -> DependencyLookup:
        """The file of each ``(group, sequence)`` of the rows that exists on disk."""
        lookup: DependencyLookup = {}
        for _, row in self.rows.iterrows():
            raw_path = str(row.get("abs_path", ""))
            if not raw_path:
                continue
            path = self.dataset.resolve_path(raw_path)
            if path.exists():
                key = (str(row.get("group", "")), str(row.get("sequence", "")))
                lookup[key] = path
        return lookup


class LabelsTerms(NamedTuple):
    """The labels terms of one run's identity.

    Attributes:
        variants: The sorted recipe variants of every labels source.
        content: The sorted digests of the authored files of every labels source.
    """

    variants: tuple[str, ...]
    content: tuple[str, ...]


def is_labels_source(value: object) -> TypeGuard[LabelsSource[str]]:
    """Whether *value* is a labels source of a string kind."""
    kind: object = getattr(value, "kind", None)
    return isinstance(value, LabelsSource) and isinstance(kind, str)


def labels_sources(feature: Feature) -> tuple[tuple[str, LabelsSource[str]], ...]:
    """The labels field of *feature*'s params and its source, in field order.

    A field whose source names no kind reads nothing and is left out.
    """
    params = getattr(feature, "params", None)
    if not isinstance(params, BaseModel):
        return ()
    found: list[tuple[str, LabelsSource[str]]] = []
    for field_name in type(params).model_fields:
        value = getattr(params, field_name, None)
        if is_labels_source(value) and value.kind:
            found.append((field_name, value))
    return tuple(found)


def labels_kinds_read(feature: Feature) -> tuple[str, ...]:
    """The label kinds that *feature*'s params read, one for each labels field.

    A kind two fields name is listed twice, in field order.
    """
    return tuple(source.kind for _, source in labels_sources(feature))


def resolve_labels_source(
    ds: Dataset,
    feature: Feature | None,
    field: str,
    source: LabelsSource[str],
    *,
    labels_run_id: str | None = None,
) -> ResolvedLabelsSource:
    """Resolve *source* once, to its lookup and its identity terms.

    The rows of the source's kind are selected with
    :func:`~mosaic.core.pipeline.labels_index.select_label_variant_rows`: an entry
    takes the variant of the nearest dataset that holds a row of it, a labelled
    row supersedes an unlabelled one within that dataset, and two genuine recipes
    raise. The lookup, the variants and the digest all read that selection.

    A non-empty *labels_run_id* is taken as given. The variants then name it
    whether or not its rows exist, so a graph that pins the variant it will
    convert is named before any row of it is written and as it executes. A
    pinned variant is a recipe, whose rows are not authored, so it has no content
    digest.

    Args:
        ds: The dataset that holds the labels index and resolves each row's path.
        feature: The feature that reads the source, or ``None`` for a read with
            no feature, as ``load_values`` makes.
        field: The params field that holds the source, or its place among the
            label sources of a ``load_values`` call.
        source: The labels source.
        labels_run_id: The pinned variant, or ``None`` for whichever variant each
            entry has.

    Raises:
        AmbiguousLabelsVariant: An entry has two recipes and none is pinned.
    """
    del feature
    kind = source.kind
    rows = select_label_variant_rows(
        labels_rows(ds, kind), labels_run_id or None, kind=kind
    )
    variants = (
        (labels_run_id,)
        if labels_run_id
        else tuple(sorted({str(r) for r in rows["run_id"] if str(r)}))
    )
    return ResolvedLabelsSource(
        field=field,
        source=source,
        variants=variants,
        content=None if labels_run_id else authored_labels_digest(ds, kind, rows),
        rows=rows,
        dataset=ds,
    )


def resolve_labels_sources(
    ds: Dataset, feature: Feature, *, labels_run_id: str | None = None
) -> dict[str, ResolvedLabelsSource]:
    """Resolve each labels source of *feature*, keyed by its params field."""
    return {
        field: resolve_labels_source(
            ds, feature, field, source, labels_run_id=labels_run_id
        )
        for field, source in labels_sources(feature)
    }


def resolve_run_labels(
    ds: Dataset,
    feature: Feature,
    scope: ResolvedScope,
    *,
    labels_run_id: str | None = None,
) -> dict[str, ResolvedLabelsSource]:
    """Resolve *feature*'s labels sources and set their terms on *scope*.

    The ``_labels`` and ``_labels_content`` terms of the run's identity come from
    the returned resolutions, which the run then reads its lookups from, so the
    identity and the files that the run reads are one read of the index.
    """
    resolved = resolve_labels_sources(ds, feature, labels_run_id=labels_run_id)
    terms = labels_terms(resolved.values())
    scope.labels_variants = terms.variants
    scope.labels_content = terms.content
    return resolved


def labels_terms(resolved: Iterable[ResolvedLabelsSource]) -> LabelsTerms:
    """The identity terms that *resolved* sources add together to a run."""
    sources = tuple(resolved)
    return LabelsTerms(
        variants=tuple(sorted({v for s in sources for v in s.variants})),
        content=tuple(sorted({s.content for s in sources if s.content is not None})),
    )
