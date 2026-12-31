"""Pin every unpinned upstream reference *before* identity is computed.

A ``Result`` -- or any of its subclasses, ``ArtifactSpec``, ``NNResult``,
``BodyScaleResult``, ``ResultColumn`` -- may be written with ``run_id=None``,
meaning "whichever run of that feature is latest". That is a convenience for the
author and a hole in the identity. :func:`~mosaic.core.pipeline.run.compute_run_id`
hashes ``feature.inputs.model_dump()``, so ``None`` is what reached the digest,
and the resolution to a concrete run happened *afterwards* -- in four separate
places, each into a local that was discarded:

- ``manifest._resolve_feature`` for a ``Result`` in ``feature.inputs``
- ``run._build_result_lookup`` for a ``Result`` in a params field
- ``run._resolve_dependencies`` for an ``ArtifactSpec``
- ``loading.build_nn_lookup`` for an ``NNResult`` pair filter

The consequence is not confined to the feature graph. ``ArtifactSpec`` extends
``Result``, and for a ``GlobalModelParams`` feature the ``templates`` reference
*is* the training set. Re-run ``extract-templates`` over a different scope, then
re-run ``xgboost`` unpinned: same identifier, same directory, a classifier
trained on the old templates, reported as cached. Six global features sit on that
path -- ``global-scaler``, ``global-tsne``, ``global-kmeans``, ``global-ward``,
``xgboost``, ``lightning-action``.

**Resolution reads the filesystem; hashing does not.** That split is why this is
a separate pass rather than a branch inside ``compute_run_id``: the hash function
stays pure and callable with no dataset, which is what lets the golden corpus pin
literal identifiers and what lets the control plane predict a ``run_id`` before
spawning work.

**A definition's references are never pinned here.** Its ``model`` and each
params field typed ``Result | None`` name one run by its id, and the pass refuses
them without one.

**It mutates the references in place.** ``Result`` and its subclasses are
``StrictModel`` -- ``extra="forbid"`` and nothing else, so no ``frozen`` and no
``validate_assignment`` -- and in-place mutation of a reference is already the
house idiom (``ArtifactSpec._derive_pattern`` writes ``self.pattern``;
``GlobalModelParams._exclusive_source`` writes ``self.templates``). Rebuilding
instead would mean assigning ``feature.inputs``, which the ``Feature`` protocol
declares read-only. Writing ``item.run_id`` on an element of the existing tuple
touches neither the tuple nor the attribute.

Two consequences of mutating rather than copying, both intended:

- The caller's reference objects are pinned as a side effect. Within one run that
  is the point -- ``_resolve_dependencies`` later reads the same objects, so it
  cannot pick a *different* "latest" than the one identity recorded, which a
  copy-based design would leave open as a race.
- The pinned value survives the process-worker round trip (``run.py`` dumps
  ``feature.inputs.model_dump()`` and the worker rebuilds it), because ``run_id``
  is a plain field of the dump.

**The ``"tracks"`` literal is deliberately untouched.** The tracks
variants a run read enter its identifier through the ``_tracks`` term, so there
is no tracks identity to pin here. Pinning it to anything that varies with
which sequences are on disk would move a scope-free feature's identifier every
time a sequence is added.

**A reference to a feature that has not run yet stays unpinned**, and is reported
as ``run_id=None``. Resolution does not raise for it: an upstream with no index
stays unpinned here and is refused when the manifest is built, where
``build_manifest`` raises ``UnrunFeatureInput`` unless it is asked to predict an
identifier with ``on_missing_run="empty"``. A params reference with no index is
refused by whichever consumer needs the file.

The references are those of :func:`~._views.feature_references`: the inputs, the
top-level params fields, matching ``_resolve_dependencies`` and
``Params.identity_dump()``, and the views over runs of a ``CameraViews`` field. The
dump asks a nested model for its own dump, and no other reference is found below
the top level. A view that names no run id is refused and never pinned.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._views import feature_references, unnamed_view
from .applied_model import refuse_applied_model
from .definitions.fit_run import (
    refuse_reference_without_inputs,
    refuse_unpinned_model,
    refuse_unpinned_reference,
)
from .track_universe import current_run_id
from .types import Feature, Result
from .types.feature import PinsFromDataset

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["Resolution", "resolution_payload", "resolve_references"]


@dataclass(frozen=True, slots=True)
class Resolution:
    """One reference and the run it was pinned to.

    Attributes:
        where: Where the reference lives on the feature -- ``inputs[<i>]``,
            ``params.<field>`` or ``views[<camera>]``. Names the site rather than
            the object so a reader of ``params.json`` can find it again.
        feature: Storage name of the upstream feature.
        run_id: The concrete run, or None when the upstream has not run yet.
            An honest None beats a confident wrong value.
    """

    where: str
    feature: str
    run_id: str | None


def resolve_references(
    ds: Dataset, feature: Feature, *, unchecked_models: Collection[str] = ()
) -> tuple[Resolution, ...]:
    """Pin every unpinned reference on *feature*, and report what was pinned.

    Mutates ``run_id`` on each ``Result``-shaped reference reachable from
    ``feature.inputs``, from the top-level fields of ``feature.params`` and from
    its views over runs.
    Already-pinned references are left exactly as the caller wrote them --
    resolution never overrides an explicit choice, and re-running the pass is a
    no-op.

    A feature that declares ``pin_from_dataset`` then sets the params fields
    that name dataset state, such as the continuous groups its folds keep
    together (:class:`~mosaic.core.pipeline.types.feature.PinsFromDataset`).

    Call it *before* ``compute_run_id``. Afterwards is the defect it fixes.

    A definition's ``model`` that names no run is refused first and never
    pinned. Fit and apply runs share one storage, and the latest run would be a
    guess (:func:`~mosaic.core.pipeline.definitions.fit_run.refuse_unpinned_model`).
    So is a run reference of a definition without a run id
    (:func:`~mosaic.core.pipeline.definitions.fit_run.refuse_unpinned_reference`),
    whatever *unchecked_models* names. So is a model reference of a built-in that
    leads to a run holding no model, such as a run that applied one, and one that
    names no run while the storage holds more than one fit
    (:func:`~mosaic.core.pipeline.applied_model.refuse_applied_model`).

    Args:
        ds: Dataset whose feature indexes name the available runs.
        feature: The feature about to be run. Modified in place.
        unchecked_models: The params fields whose model reference is not checked
            for a model, because it names a fit that is still to run or because
            the caller loads no model. A run of the step checks every field.

    Returns:
        One :class:`Resolution` per reference examined, in the order examined:
        inputs first, then params fields in declaration order, then views in
        camera order. References with an empty feature name are skipped and
        absent from the report -- that is the unset ``GlobalModelParams.templates`` default, not a dependency.

    Raises:
        ValueError: A view over a run names no run id.
        DefinitionModelMissing: A definition's ``model`` names no run, or a
            built-in's model reference leads to no model, or names no run while
            the storage holds more than one fit.
        DefinitionModelRefused: A definition's ``model`` names no run of another
            storage than the definition's own, or a built-in's model reference
            names a run that applied a model.
        DefinitionReferenceMissing: A run reference of a definition has no run id.
        LinkUnreachableError: A definition's ``model`` or run reference names no
            run, no dataset read holds a run that it could name, and a link
            providing features is unreachable.
    """
    refuse_unpinned_model(ds, feature)
    refuse_reference_without_inputs(feature)
    refuse_unpinned_reference(ds, feature)
    refuse_applied_model(ds, feature, unchecked=unchecked_models)
    unnamed = unnamed_view(feature)
    if unnamed is not None:
        raise ValueError(unnamed[1])
    resolutions: list[Resolution] = []
    for where, reference in feature_references(feature):
        record = _pin(ds, reference, where)
        if record is not None:
            resolutions.append(record)

    if isinstance(feature, PinsFromDataset):
        feature.pin_from_dataset(ds)

    return tuple(resolutions)


def resolution_payload(
    resolutions: tuple[Resolution, ...],
) -> list[dict[str, str | None]]:
    """Render *resolutions* for the ``_resolved`` section of ``params.json``.

    Provenance, never identity: it records what the identifier already covers,
    so hashing it would be redundant, and it is written to the save payload
    rather than the hash payload. A reverse-dependency walk (``provenance``)
    reads it to answer "which templates run did this classifier train on".
    """
    return [
        {"where": r.where, "feature": r.feature, "run_id": r.run_id}
        for r in resolutions
    ]


def _pin(ds: Dataset, reference: Result[str], where: str) -> Resolution | None:
    """Fill in *reference*'s ``run_id`` if it is unset; report either way."""
    feature_name = reference.feature
    if not feature_name:
        return None
    if reference.run_id is None:
        reference.run_id = _latest_run_id(ds, feature_name)
    return Resolution(where=where, feature=feature_name, run_id=reference.run_id)


def _latest_run_id(ds: Dataset, feature_name: str) -> str | None:
    """The upstream's current run, or None when it has not run here yet.

    Uses the same rule as every consumer of an unpinned reference --
    ``track_universe.current_run_id`` -- so pinning cannot change *which* run a run
    would have read. That sentence used to be here and be false: this sorted on the
    recorded timestamps while the query path walked the chain, so the two disagreed
    on exactly the dataset the chain walk exists for.

    ``FileNotFoundError`` is a missing index (the feature has never run in this
    dataset); ``ValueError`` is an index with no rows (created by ``ensure()``,
    not yet written to). Both mean the same thing here.
    """
    try:
        return current_run_id(ds, feature_name)
    except (FileNotFoundError, ValueError):
        return None
