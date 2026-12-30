"""The runs that a definition may name, and the refusals of a reference.

A definition that declares ``fits = True`` and is given a ``model`` applies one
fit of the same version over the same inputs, named by its run id. Fit and apply
runs share the definition's storage. A reference without a run id is therefore
refused, and the refusal names the fits it could name.

A params field typed ``Result | None`` names a run of another feature, whose
output table the definition reads. It is refused without a run id, and also when
no dataset read holds the run or an output of it. A run that settled with no rows
by rule is accepted.

Every read goes through the lookup of ``ds.lookup_order("features")``: a run that
a linked dataset holds is a candidate, written ``<run_id> (link <link id>)``.
Without a candidate, an unreachable link that provides features raises
:class:`~mosaic.core.dataset.LinkUnreachableError`, because the offline link may
hold the run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.loader import (
    applied_definition,
    definition_ref_of,
    definition_run_references,
)
from mosaic.core.pipeline.definitions.store import (
    MODEL_FIELD,
    DefinitionModelMissing,
    DefinitionModelRefused,
    DefinitionReferenceMissing,
)
from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME
from mosaic.core.pipeline.index import (
    DriftReads,
    feature_index_path,
    feature_rows,
    feature_run_file,
)
from mosaic.core.pipeline.inventory.params import read_linked_run_params
from mosaic.core.pipeline.storage_names import derive_storage_name

if TYPE_CHECKING:
    from mosaic.core.pipeline.types.feature import Feature
    from mosaic.core.pipeline.types.results import DefinitionModel, Result

__all__ = [
    "FitCandidate",
    "FitRunReason",
    "fit_run_candidates",
    "is_apply_text",
    "linked_run_holders",
    "other_feature_text",
    "other_version_text",
    "refuse_unpinned_model",
    "refuse_unpinned_reference",
    "refuse_unusable_fit_run",
    "refuse_unusable_reference_run",
    "refuse_unusable_reference_runs",
    "unpinned_reference_text",
    "unpinned_text",
]

type FitRunReason = Literal[
    "unpinned", "missing", "unfitted", "other_feature", "is_apply", "other_version"
]
"""Why a run refuses the fit run that a ``model`` reference leads to."""

_FITTING_AGAIN: Final = "Fitting now would compute again a fit it may hold."
"""What a refusal names as the cost of answering while a link is unreachable."""

_WITHOUT_TABLE: Final = "Answering now could treat as absent a table it may hold."
"""The same, for a reference to another run."""


@dataclass(frozen=True, slots=True)
class FitCandidate:
    """A fit run that an unpinned ``model`` could name.

    Attributes:
        run_id: The fit's run id.
        link_id: The link of the dataset that holds the run, ``""`` for the
            reading dataset itself.
    """

    run_id: str
    link_id: str

    @property
    def label(self) -> str:
        """The run id, followed by its link when a linked dataset holds the run."""
        return _linked_label(self.run_id, self.link_id)


def _linked_label(run_id: str, link_id: str) -> str:
    """*run_id*, followed by *link_id* when a linked dataset holds the run."""
    return run_id if not link_id else f"{run_id} (link {link_id})"


def fit_run_candidates(
    ds: Dataset, storage: str, digest: str
) -> tuple[FitCandidate, ...]:
    """The fits in *storage* made by the version *digest*, sorted by run id.

    A fit is a run root whose ``params.json`` records the version *digest* and no
    ``model``, and which holds ``fit_scope.json``, the file a fit writes after it
    saves its state. The run roots are listed from the storage's directory in
    each dataset of the lookup order, not from an index, since a fit that saved
    its state may have no index row yet. A run id is listed once, from the first
    dataset that holds it.

    Args:
        ds: The dataset reading.
        storage: The definition's storage directory.
        digest: The full digest of the applying version.

    Returns:
        The candidates, sorted by run id.
    """
    holders = linked_run_holders(ds, storage)
    return tuple(
        FitCandidate(run_id, holders[run_id])
        for run_id in sorted(holders)
        if _is_fit_of(ds, storage, run_id, digest)
    )


def linked_run_holders(ds: Dataset, storage: str) -> dict[str, str]:
    """Each run directory of *storage*, and the link of the dataset that holds it.

    The directories are listed in each dataset of ``ds.lookup_order("features")``,
    not read from an index. A run id maps to the first dataset that holds it,
    ``""`` for *ds* itself.
    """
    holders: dict[str, str] = {}
    for linked in ds.lookup_order("features"):
        directory = feature_index_path(linked.dataset, storage).parent
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if child.is_dir():
                _ = holders.setdefault(child.name, linked.link_id)
    return holders


def _is_fit_of(ds: Dataset, storage: str, run_id: str, digest: str) -> bool:
    """Whether the run *run_id* is a saved fit of the version *digest*."""
    params = read_linked_run_params(ds, storage, run_id).params
    if params is None or params.definition is None:
        return False
    if params.definition.digest != digest or params.params.get(MODEL_FIELD) is not None:
        return False
    return feature_run_file(ds, storage, run_id, FIT_SCOPE_NAME) is not None


def refuse_unpinned_model(ds: Dataset, feature: Feature) -> None:
    """Refuse a ``model`` of *feature* that names no run.

    It acts only on a definition given a ``model`` whose ``run_id`` is ``None``,
    and returns without a read for a pinned reference, a built-in and a feature
    given no model.

    Args:
        ds: The dataset reading.
        feature: The feature about to be resolved.

    Raises:
        DefinitionModelRefused: The reference names another storage than
            *feature*'s own (``other_feature``).
        LinkUnreachableError: No dataset read holds a fit of the version, and a
            link that provides features is unreachable.
        DefinitionModelMissing: The reference names no run (``unpinned``), with
            the fits of the version as its candidates.
    """
    applied = applied_definition(feature)
    if applied is None or applied[0].run_id is not None:
        return
    model, definition = applied
    name = definition.name
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    if model.feature != storage:
        raise _other_feature(name, model.feature, None, storage)
    offline = ds.fresh_unreachable_links("features")
    candidates = fit_run_candidates(ds, storage, definition.digest)
    if not candidates:
        ds.refuse_while_unreachable(
            "features",
            offline,
            f"whether def:{name} has a fit of this version",
            _FITTING_AGAIN,
        )
    message = unpinned_text(
        name, storage, [candidate.label for candidate in candidates]
    )
    raise DefinitionModelMissing(
        name,
        model.feature,
        None,
        "unpinned",
        message,
        candidates=[candidate.run_id for candidate in candidates],
    )


def refuse_unusable_fit_run(
    ds: Dataset, model: DefinitionModel, *, name: str, digest: str, storage: str
) -> None:
    """Refuse a pinned ``model`` that names no saved fit of the applying version.

    The run named is read through the lookup of ``ds.lookup_order("features")``:
    its ``params.json`` and the presence of its ``fit_scope.json``. A reference
    without a run id is :func:`refuse_unpinned_model`'s, and returns here.

    Args:
        ds: The dataset reading.
        model: The reference, which names a run.
        name: The applying definition's name.
        digest: The full digest of the applying version.
        storage: The applying step's storage directory.

    Raises:
        DefinitionModelRefused: The reference names another storage, or a run of
            another definition (``other_feature``), a run that applies a model
            itself (``is_apply``) or a fit of another version (``other_version``).
        LinkUnreachableError: No dataset read holds the run or its saved fit, and
            a link that provides features is unreachable.
        DefinitionModelMissing: No dataset read holds the run (``missing``) or its
            saved fit (``unfitted``).
    """
    run_id = model.run_id
    if run_id is None:
        return
    offline = ds.fresh_unreachable_links("features")
    if model.feature != storage:
        raise _other_feature(name, model.feature, run_id, storage)
    params = read_linked_run_params(ds, storage, run_id).params
    if params is None:
        ds.refuse_while_unreachable(
            "features",
            offline,
            f"whether run {run_id} of {storage} exists",
            _FITTING_AGAIN,
        )
        raise DefinitionModelMissing(
            name,
            storage,
            run_id,
            "missing",
            f"def:{name}'s 'model' names run {run_id} of {storage}, which does not "
            "exist. A step given a model applies it and fits nothing, so run the fit "
            "first",
        )
    fitted_by = params.definition
    if fitted_by is None or fitted_by.name != name:
        raise _other_feature(name, model.feature, run_id, storage)
    if params.params.get(MODEL_FIELD) is not None:
        raise DefinitionModelRefused(
            name,
            storage,
            run_id,
            "is_apply",
            is_apply_text(name, f"run {run_id}"),
        )
    if fitted_by.digest != digest:
        raise DefinitionModelRefused(
            name,
            storage,
            run_id,
            "other_version",
            other_version_text(name, f"run {run_id}", fitted_by.digest, digest),
        )
    if feature_run_file(ds, storage, run_id, FIT_SCOPE_NAME) is None:
        ds.refuse_while_unreachable(
            "features",
            offline,
            f"whether run {run_id} of {storage} has saved its fit",
            _FITTING_AGAIN,
        )
        raise DefinitionModelMissing(
            name,
            storage,
            run_id,
            "unfitted",
            f"run {run_id} of {storage} has not saved its fit. Let the fit finish, "
            "or run it again",
        )


def unpinned_text(name: str, feature: str, candidates: Sequence[str] | None) -> str:
    """The sentence for a ``model`` that names no run of *feature*.

    Args:
        name: The applying definition's name.
        feature: The storage the reference names.
        candidates: The fits the reference could name, as written to the user.
            ``None`` when no dataset was read, so the fits are unknown.
    """
    opening = (
        f"def:{name}'s 'model' names no run of {feature}. An apply reads one fit, "
        "named by its run id"
    )
    spelling = 'reference the fit step as {"step": ...}'
    if candidates is None:
        return f"{opening}: give run_id, or {spelling}"
    if not candidates:
        return f"{opening}, and no fit of this version exists: run the fit first"
    return f"{opening}: give run_id, one of {', '.join(candidates)}, or {spelling}"


def other_feature_text(name: str, feature: str, storage: str) -> str:
    """The sentence for a ``model`` of *feature* in a step of *storage*."""
    return (
        f"def:{name}'s 'model' names {feature}, and this step stores under "
        f"{storage}. A model is applied by the definition that fitted it, over the "
        f"same inputs: name a step of def:{name} that reads them"
    )


def is_apply_text(name: str, subject: str) -> str:
    """The sentence for a ``model`` naming *subject*, which applies a model.

    *subject* reads as ``run <run id>`` or ``step '<id>'``.
    """
    return (
        f"def:{name}'s 'model' names {subject}, which applies a model itself and "
        "holds no fit. Name the step that fits"
    )


def other_version_text(name: str, subject: str, fit_digest: str, digest: str) -> str:
    """The sentence for a ``model`` naming *subject*, fitted by a version.

    Args:
        name: The applying definition's name.
        subject: ``run <run id>`` or ``step '<id>'``.
        fit_digest: The digest of the version that made the fit.
        digest: The digest of the applying version.
    """
    fit_version = fit_digest[:12]
    return (
        f"def:{name}'s 'model' names {subject}, fitted by version {fit_version} of "
        f"def:{name}, and this step runs version {digest[:12]}. An apply reads a "
        "fit of its own version: fit again with this version, or run this step as "
        f"def:{name}@{fit_version}"
    )


def _other_feature(
    name: str, feature: str, run_id: str | None, storage: str
) -> DefinitionModelRefused:
    """The refusal of a reference to *feature*, a run the step does not store."""
    return DefinitionModelRefused(
        name,
        feature,
        run_id,
        "other_feature",
        other_feature_text(name, feature, storage),
    )


def refuse_unpinned_reference(ds: Dataset, feature: Feature) -> None:
    """Refuse the first run reference of a definition that has no run id.

    It returns without a read for a built-in feature and for a definition whose
    references are all pinned.

    Args:
        ds: The dataset reading.
        feature: The feature about to be resolved.

    Raises:
        DefinitionReferenceMissing: A reference names no run (``unpinned``), with
            the runs of its storage that it could name as candidates.
        LinkUnreachableError: No dataset read holds a run that the reference
            could name, and a link that provides features is unreachable.
    """
    definition = definition_ref_of(type(feature))
    if definition is None:
        return
    name = definition.name
    for field, reference in definition_run_references(feature).items():
        if reference.run_id is not None:
            continue
        storage = reference.feature
        holders: dict[str, str] = {}
        run_ids: list[str] = []
        # An empty name is not listed: its directory is the features root.
        if storage:
            offline = ds.fresh_unreachable_links("features")
            holders = linked_run_holders(ds, storage)
            run_ids = _readable_runs(ds, storage, sorted(holders))
            if not run_ids:
                ds.refuse_while_unreachable(
                    "features",
                    offline,
                    f"whether {storage} has a run that def:{name} can read",
                    _WITHOUT_TABLE,
                )
        labels = [_linked_label(run_id, holders[run_id]) for run_id in run_ids]
        raise DefinitionReferenceMissing(
            name,
            field,
            storage,
            None,
            "unpinned",
            unpinned_reference_text(name, field, storage, labels),
            candidates=run_ids,
        )


def refuse_unusable_reference_runs(ds: Dataset, feature: Feature) -> None:
    """Refuse a definition's first run reference that names no run to read.

    It applies :func:`refuse_unusable_reference_run` to each reference of
    *feature* (:func:`~.loader.definition_run_references`).
    """
    definition = definition_ref_of(type(feature))
    if definition is None:
        return
    for field, reference in definition_run_references(feature).items():
        refuse_unusable_reference_run(ds, reference, name=definition.name, field=field)


def refuse_unusable_reference_run(
    ds: Dataset, reference: Result[str], *, name: str, field: str
) -> None:
    """Refuse a pinned run reference that leads to no table.

    A run is accepted when a dataset of ``ds.lookup_order("features")`` has an
    index row of it, whether or not the row's file is there, or when it settled
    with no rows by rule. A reference without a run id is
    :func:`refuse_unpinned_reference`'s, and returns here.

    Args:
        ds: The dataset reading.
        reference: The reference.
        name: The reading definition's name.
        field: The params field that holds the reference.

    Raises:
        DefinitionReferenceMissing: No dataset read holds the run (``missing``),
            or the run wrote no output (``no_output``).
        LinkUnreachableError: No dataset read shows an output of the run, and a
            link that provides features is unreachable.
    """
    run_id = reference.run_id
    if run_id is None:
        return
    storage = reference.feature
    if not storage:
        message = (
            f"def:{name}'s {field!r} names run {run_id} of no feature. Give the "
            "storage name of the run beside its run_id"
        )
        raise DefinitionReferenceMissing(
            name, field, storage, run_id, "missing", message
        )
    offline = ds.fresh_unreachable_links("features")
    if _readable_runs(ds, storage, [run_id]):
        return
    params = read_linked_run_params(ds, storage, run_id).params
    ds.refuse_while_unreachable(
        "features",
        offline,
        f"whether run {run_id} of {storage} has an output",
        _WITHOUT_TABLE,
    )
    opening = f"def:{name}'s {field!r} names run {run_id} of {storage}"
    if params is None:
        message = f"{opening}, which does not exist. Run {storage} first"
        raise DefinitionReferenceMissing(
            name, field, storage, run_id, "missing", message
        )
    message = f"{opening}, which wrote no output. Name a run that computed an entry"
    raise DefinitionReferenceMissing(name, field, storage, run_id, "no_output", message)


def _readable_runs(ds: Dataset, storage: str, run_ids: Sequence[str]) -> list[str]:
    """The runs of *run_ids* that a reference to *storage* may name, in order.

    Such a run has an index row in a dataset of the lookup order, or settled with
    no rows by rule.
    """
    indexed = {str(run_id) for run_id in feature_rows(ds, storage)["run_id"]}
    reads = DriftReads(ds)
    return [
        run_id
        for run_id in run_ids
        if run_id in indexed or reads.wrote_no_row_by_rule(storage, run_id)
    ]


def unpinned_reference_text(
    name: str, field: str, feature: str, candidates: Sequence[str] | None
) -> str:
    """The sentence for a run reference that has no run id.

    Args:
        name: The reading definition's name.
        field: The params field that holds the reference.
        feature: The storage the reference names, ``""`` for none.
        candidates: The runs the reference could name, as written to the user.
            ``None`` when the runs are unknown because no dataset was read.
    """
    spelling = 'reference the step that computes it as {"step": ...}'
    if not feature:
        return (
            f"def:{name}'s {field!r} names no run. Give the feature and run_id of "
            f"one, or {spelling}"
        )
    opening = (
        f"def:{name}'s {field!r} names no run of {feature}. A reference reads one "
        "run, named by its run id"
    )
    if candidates is None:
        return f"{opening}: give run_id, or {spelling}"
    if not candidates:
        return f"{opening}, and no run of it has an output: run {feature} first"
    return f"{opening}: give run_id, one of {', '.join(candidates)}, or {spelling}"
