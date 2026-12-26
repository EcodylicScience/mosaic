"""The refusals of a model reference of a built-in that names no one model.

A feature given a ``model`` applies it, fits nothing and saves no model, so its
run holds none to apply in turn. The refusal names the run that fitted, read from
the params the applying run recorded. Every built-in with a fitted-model param is
covered, the warm start ``init_from`` of ``sequence-classifier`` included. A
definition's ``model`` is not a reference of this kind, and
:mod:`~mosaic.core.pipeline.definitions.fit_run` refuses it.

A run that holds a file matching the reference's pattern is never refused: it has
a model to load. A run that no dataset holds is left to the run itself.
A plan or a pipeline that names the run of a fit it is still to run does not
check that reference. The run holds no model until the fit has run, and a
refusal would stop the fit that writes it.

A reference without a run id is checked before it is pinned, since fit and apply
runs share one storage. It is refused when the storage holds more than one fit,
since no run can be chosen for the caller, and when the run it would be pinned to
holds no model. A storage with one fit, and no later run, is pinned to it. A fit
is a run that holds a model file, read from the run directories of the reading
dataset and its links. The cameras of a dataset share one storage, so a feature
fitted for each camera holds one fit for each.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mosaic.core.pipeline.definitions.fit_run import FitCandidate, linked_run_holders
from mosaic.core.pipeline.definitions.store import (
    MODEL_FIELD,
    DefinitionModelMissing,
    DefinitionModelRefused,
)
from mosaic.core.pipeline.index import (
    AmbiguousArtifactFile,
    feature_rows,
    feature_run_roots,
    resolve_artifact_file,
)
from mosaic.core.pipeline.inventory.params import RunParamsRead, read_linked_run_params
from mosaic.core.pipeline.track_universe import AmbiguousTrackLeaf, current_run_id
from mosaic.core.pipeline.types.artifacts import ArtifactSpec, ParquetArtifact

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.types.feature import Feature

__all__ = [
    "MODEL_FOLDER_FIELD",
    "UnusableModel",
    "find_unusable_model",
    "fitted_model_fields",
    "model_folder_text",
    "refuse_applied_model",
]

MODEL_FOLDER_FIELD = "model_dir"
"""The param of ``feral`` that applies a checkpoint folder, which no run fitted."""


@dataclass(frozen=True, slots=True)
class UnusableModel:
    """A model reference that picks no model to apply, and the refusal of it.

    Its run holds no model, or it names no run while the storage holds more than
    one fit.

    Attributes:
        field: The params field holding the reference.
        refusal: What a run of the step raises.
    """

    field: str
    refusal: DefinitionModelMissing | DefinitionModelRefused


def fitted_model_fields(cls: type) -> tuple[str, ...]:
    """The params fields that the feature class *cls* declares as naming a fitted model.

    A feature that fits and declares none names ``model``.
    """
    default = (MODEL_FIELD,) if getattr(cls, "fits", False) is True else ()
    declared = cast("tuple[str, ...]", getattr(cls, "fitted_model_fields", default))
    return tuple(declared)


def model_folder_text(folder: object) -> str:
    """What to give in place of a run that applied the model folder *folder*."""
    return f"Pass the same {MODEL_FOLDER_FIELD}: {str(folder)!r}"


def refuse_applied_model(
    ds: Dataset, feature: Feature, *, unchecked: Collection[str] = ()
) -> None:
    """Refuse a model reference of *feature* that picks no model to apply.

    Its run holds no model, or it names no run while the storage holds more than
    one fit.

    Args:
        ds: The dataset reading, whose ``features`` lookup order decides.
        feature: The feature about to be resolved, with its references as the
            caller wrote them.
        unchecked: The params fields whose reference is not checked.

    Raises:
        DefinitionModelRefused: The run named applied a model itself
            (``is_apply``).
        DefinitionModelMissing: The run named holds no model and its
            ``params.json`` is absent or unreadable (``unfitted``). Or the
            reference names no run (``unpinned``), with the fits of the storage
            as its candidates, and the storage holds more than one fit or the
            run it would read holds no model.
    """
    unusable = find_unusable_model(ds, feature, unchecked=unchecked)
    if unusable is not None:
        raise unusable.refusal


def find_unusable_model(
    ds: Dataset, feature: Feature, *, unchecked: Collection[str] = ()
) -> UnusableModel | None:
    """The first model reference of *feature* that picks no model to apply.

    Its run holds no model, or it names no run while the storage holds more than
    one fit.

    Reads only, and returns without a read for a feature that references no
    model of its own.

    Args:
        ds: The dataset reading, whose ``features`` lookup order decides.
        feature: The feature about to be resolved.
        unchecked: The params fields whose reference is not checked.

    Returns:
        The field and its refusal, or ``None``.
    """
    for reference in _own_references(feature):
        if reference.field in unchecked:
            continue
        refusal = (
            _unpinned_refusal(ds, feature, reference)
            if reference.run_id is None
            else _pinned_refusal(ds, feature, reference, reference.run_id)
        )
        if refusal is not None:
            return UnusableModel(reference.field, refusal)
    return None


@dataclass(frozen=True, slots=True)
class _Reference:
    """A params reference to a model that the referring feature writes.

    Attributes:
        field: The params field holding the reference.
        storage: The feature storage directory it names.
        run_id: The run it names, or ``None``.
        pattern: The glob of the model file in a run.
    """

    field: str
    storage: str
    run_id: str | None
    pattern: str


def _own_references(feature: Feature) -> Iterator[_Reference]:
    """Each params reference of *feature* to a model that *feature* itself writes."""
    params = feature.params
    for field in type(params).model_fields:
        value: object = getattr(params, field)
        if not isinstance(value, ArtifactSpec):
            continue
        # A reference's load type is its own business, so only the fields that
        # every reference has are read off it.
        spec = cast("ParquetArtifact", value)
        if spec.pinned_feature() == feature.name:
            yield _Reference(field, spec.feature, spec.run_id, spec.pattern)


@dataclass(frozen=True, slots=True)
class _Run:
    """What the datasets read hold of one run.

    Attributes:
        storage: The run's feature storage directory.
        run_id: The run.
        exists: Whether a dataset read holds a directory of the run.
        holds_model: Whether such a directory holds a file the reference reads.
        read: The run's ``params.json``.
    """

    storage: str
    run_id: str
    exists: bool
    holds_model: bool
    read: RunParamsRead

    @property
    def label(self) -> str:
        """The run as a message names it."""
        return f"run {self.run_id} of {self.storage}"

    def applied(self, fields: Sequence[str]) -> Mapping[str, object] | None:
        """The run's params when they set a field of *fields*, else ``None``."""
        if self.read.params is None:
            return None
        params = self.read.params.params
        return params if any(params.get(f) is not None for f in fields) else None

    def why_unusable(self, fields: Sequence[str]) -> str:
        """Why the run has no model to apply, or ``""`` where it may have one."""
        if self.holds_model or not self.exists:
            return ""
        if self.read.params is None:
            state = "is missing" if self.read.state == "absent" else "cannot be read"
            return f"holds no model, and its params.json {state}"
        if self.applied(fields) is not None:
            return "applied a model and holds none"
        return ""


def _read_run(ds: Dataset, reference: _Reference, storage: str, run_id: str) -> _Run:
    """Read the run *run_id* of *storage* for *reference*."""
    roots = feature_run_roots(ds, storage, run_id)
    try:
        holds_model = any(
            resolve_artifact_file(reference.field, storage, root, reference.pattern)
            is not None
            for root in roots
        )
    except AmbiguousArtifactFile:
        holds_model = True
    return _Run(
        storage,
        run_id,
        bool(roots),
        holds_model,
        read_linked_run_params(ds, storage, run_id),
    )


def _advice(
    ds: Dataset, reference: _Reference, run: _Run, fields: Sequence[str]
) -> str:
    """What to name in place of *run*, which holds no model.

    It names the run that *run* recorded as its model, when that run is readable
    and holds a model. Anything else names no run.
    """
    another = "Name a run that fitted"
    params = run.applied(fields)
    if params is None:
        return f"So the run that fitted is unknown. {another}"
    folder = params.get(MODEL_FOLDER_FIELD)
    if folder is not None and reference.field == MODEL_FIELD:
        return model_folder_text(folder)
    recorded = params.get(MODEL_FIELD)
    if not isinstance(recorded, Mapping):
        return another
    model = cast("Mapping[str, object]", recorded)
    storage, run_id = model.get("feature"), model.get("run_id")
    if not isinstance(storage, str) or not isinstance(run_id, str):
        return another
    source = _read_run(ds, reference, storage, run_id)
    if source.read.params is None:
        return f"The run it read, {source.label}, cannot be read. {another}"
    if not source.holds_model:
        if source.applied(fields) is not None:
            return f"The run it read, {source.label}, applied one too. {another}"
        return f"The run it read, {source.label}, holds no model. {another}"
    return f"Name the run that fitted it: {source.label}"


def _pinned_refusal(
    ds: Dataset, feature: Feature, reference: _Reference, run_id: str
) -> DefinitionModelMissing | DefinitionModelRefused | None:
    """The refusal of a reference that names *run_id*, or ``None``."""
    fields = fitted_model_fields(type(feature))
    run = _read_run(ds, reference, reference.storage, run_id)
    why = run.why_unusable(fields)
    if not why:
        return None
    message = (
        f"{feature.name}'s {reference.field!r} names {run.label}, which {why}. "
        f"{_advice(ds, reference, run, fields)}"
    )
    if run.applied(fields) is not None:
        return DefinitionModelRefused(
            feature.name, run.storage, run_id, "is_apply", message
        )
    return DefinitionModelMissing(
        feature.name, run.storage, run_id, "unfitted", message
    )


def _unpinned_refusal(
    ds: Dataset, feature: Feature, reference: _Reference
) -> DefinitionModelMissing | None:
    """The refusal of a reference without a run id, or ``None``.

    It refuses when the storage holds more than one fit, when the run the
    reference would be pinned to holds no model, and when no run can be chosen
    while the storage holds such a run.
    """
    storage = reference.storage
    fits = _fits(ds, reference)
    if len(fits) > 1:
        labels = ", ".join(fit.label for fit in fits)
        return _unpinned_missing(
            feature,
            reference,
            fits,
            "it holds more than one fit",
            f"Give run_id, one of {labels}, or in a recipe name the step that "
            'fits as {"step": ...}',
        )
    fields = fitted_model_fields(type(feature))
    latest: _Run | None = None
    try:
        latest = _read_run(ds, reference, storage, current_run_id(ds, storage))
    except (FileNotFoundError, ValueError):
        return None
    except AmbiguousTrackLeaf:
        runs = sorted({str(value) for value in feature_rows(ds, storage)["run_id"]})
        found = (_read_run(ds, reference, storage, run_id) for run_id in runs)
        if not any(run.applied(fields) and not run.holds_model for run in found):
            return None
        why = "it holds runs that applied a model and hold none"
    else:
        unusable = latest.why_unusable(fields)
        if not unusable:
            return None
        why = f"the run it would read, {latest.run_id}, {unusable}"

    if fits:
        advice = f"Give run_id {fits[0].label}"
    elif latest is not None:
        advice = _advice(ds, reference, latest, fields)
    else:
        advice = "No run there holds a model: run the fit first"
    return _unpinned_missing(feature, reference, fits, why, advice)


def _unpinned_missing(
    feature: Feature,
    reference: _Reference,
    fits: Sequence[FitCandidate],
    why: str,
    advice: str,
) -> DefinitionModelMissing:
    """The ``unpinned`` refusal of *reference*, with *fits* as its candidates."""
    return DefinitionModelMissing(
        feature.name,
        reference.storage,
        None,
        "unpinned",
        (
            f"{feature.name}'s {reference.field!r} names no run of "
            f"{reference.storage}, and {why}. {advice}"
        ),
        candidates=[fit.run_id for fit in fits],
    )


def _fits(ds: Dataset, reference: _Reference) -> tuple[FitCandidate, ...]:
    """The runs of the storage that hold a model, sorted by run id."""
    fits: list[FitCandidate] = []
    holders = linked_run_holders(ds, reference.storage)
    for run_id, link_id in sorted(holders.items()):
        run = _read_run(ds, reference, reference.storage, run_id)
        if run.holds_model:
            fits.append(FitCandidate(run_id, link_id))
    return tuple(fits)
