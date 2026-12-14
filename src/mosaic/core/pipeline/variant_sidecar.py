"""A tracks variant's ``params.json``, typed, and how its records merge.

The vocabulary that a variant's sidecar is written and read with, below the writers
of the index (:mod:`mosaic.core.pipeline.index_commit`), so that the commit can merge
the records of a variant without importing a module that imports it back.
:func:`merge_variant_params` folds the
:class:`~mosaic.core.pipeline.rows_file.VariantParams` records of a variant over the
file as it is, and :data:`VARIANT_PARAMS_RULE` names the file and the merge for the
generation that writes it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .generations import SidecarRule
from .rows_file import IndexMutation, VariantParams

__all__ = [
    "TRACKS_IDENTITY_SCHEME",
    "VARIANT_PARAMS_RULE",
    "VariantSidecar",
    "merge_variant_params",
    "observed_models",
    "recorded_models",
    "variant_params_path",
    "variant_sidecar_document",
]

TRACKS_IDENTITY_SCHEME: Final = "2"
"""The contract that a tracks variant is written under today.

Per family, like ``FEATURE_IDENTITY_SCHEME`` and ``OP_IDENTITY_SCHEME``: one
number cannot honestly cover several independent hash functions, and a marker
that lies is worse than none. Tracks variants are born marked -- they did not
exist before scheme 1 -- so nothing has to be retrofitted.

Scheme 2: an inference variant's ``model`` term *names* the model -- its
training run, or the weights' content digest when it was handed in as a bare
path -- where scheme 1 digested the path string. Under scheme 1 two detectors
sitting at one path shared one variant, and moving unchanged weights minted a
new one. Only ``tracks_identity.infer_variant_payload`` is affected; a converted or
tracked variant's payload is untouched, and scheme-1 sidecars stay on disk saying so.
"""


class VariantSidecar(BaseModel):
    """A variant's ``params.json``, typed.

    :func:`~mosaic.core.pipeline.tracks_identity.write_tracks_variant` and the label
    writer in :mod:`mosaic.core.pipeline.labels_identity` record the same keys, and
    ``kind`` is populated for labels only. ``params`` is the hashed payload.
    """

    model_config = ConfigDict(extra="ignore")

    identity_scheme: str = ""
    op: str = ""
    version: str = ""
    kind: str = ""
    params: dict[str, object] = Field(default_factory=dict)
    observed: dict[str, str] = Field(default_factory=dict)


_MODELS: Final = "models"
"""The ``observed`` key that records every model a variant was made with.

Each model is named by its training run id, or, when it was handed in by path, by
the content digest that model resolution reports for it alone. The names are
comma-joined in the order the run gave the models: each member of a SLEAP model
set, the one model of any other tracker or inference op, and TREx's detection
model before its identification model. A set of several references has no one
run to name it, and its payload names it by a digest over all its artifacts,
which equals no member's.

A record without the key comes from a producer that runs no model (a conversion,
``resample-tracks`` or ``upgrade-tracks``), or from a run of a model that predates
the key. ``mosaic reconcile`` keeps the ``observed`` of the record that it
re-addresses, with or without the key. A search judges such a record by its
payload, which names no model when its producer runs none.
"""


def observed_models(models: Sequence[str]) -> dict[str, str]:
    """Return the ``observed`` entry that records the *models* a run used.

    Provenance and never identity, so recording the models moves no identifier.
    A run that used no model records the key empty, which a search reads as
    made with no model without consulting the payload.

    Args:
        models: Each model's training run id or content digest, in the order
            the run gave them.
    """
    return {_MODELS: ",".join(models)}


def recorded_models(sidecar: VariantSidecar) -> tuple[str, ...] | None:
    """Return the models that :func:`observed_models` recorded in *sidecar*.

    ``None`` when the record has no such entry: its producer runs no model, or
    it was written before the entry was.
    """
    joined = sidecar.observed.get(_MODELS)
    return None if joined is None else _split_models(joined)


def _split_models(joined: str) -> tuple[str, ...]:
    """The models in one ``observed`` value that :func:`observed_models` joined."""
    return tuple(model for model in joined.split(",") if model)


def variant_params_path(mutation: IndexMutation) -> str:
    """The ``params.json`` of the variant that *mutation* names.

    Raises:
        TypeError: *mutation* is not a record of a variant's parameters.
    """
    if not isinstance(mutation, VariantParams):
        msg = f"{type(mutation).__name__} is not a record of a variant's parameters"
        raise TypeError(msg)
    return f"{mutation.tracks_root}/{mutation.run_id}/params.json"


def variant_sidecar_document(
    mutation: VariantParams, previous: VariantSidecar | None
) -> dict[str, object]:
    """The document of *mutation* written over *previous*, the record before it.

    The write replaces what was observed, except the models that made the variant
    (:func:`observed_models`), which it keeps as a union, those recorded first.
    """
    kept = dict(mutation.observed or {})
    before = recorded_models(previous) if previous is not None else None
    if before is not None:
        given = _split_models(kept.get(_MODELS, ""))
        merged = [*before, *(model for model in given if model not in before)]
        kept.update(observed_models(merged))
    return {
        "identity_scheme": TRACKS_IDENTITY_SCHEME,
        "op": mutation.operation,
        "version": mutation.version,
        "params": dict(mutation.params_identity),
        "observed": kept,
    }


def merge_variant_params(
    current: bytes | None, mutations: Sequence[IndexMutation]
) -> bytes:
    """The ``params.json`` bytes after *mutations* are written over *current*.

    Each record in order replaces the document and unions its models with those of
    the record before it, so the models of every shard of a variant remain in the
    order they were committed.

    Args:
        current: The file as it is, ``None`` when it does not exist. An empty or
            unreadable file counts as absent.
        mutations: The :class:`~mosaic.core.pipeline.rows_file.VariantParams`
            records of one variant, in commit order.

    Raises:
        ValueError: *mutations* holds no record of a variant's parameters.
    """
    previous = _sidecar_of(current)
    document: dict[str, object] | None = None
    for mutation in mutations:
        if not isinstance(mutation, VariantParams):
            continue
        document = variant_sidecar_document(mutation, previous)
        previous = VariantSidecar.model_validate(document)
    if document is None:
        msg = "no record of a variant's parameters to merge"
        raise ValueError(msg)
    return json.dumps(document, indent=2).encode("utf-8")


def _sidecar_of(data: bytes | None) -> VariantSidecar | None:
    if data is None:
        return None
    try:
        return VariantSidecar.model_validate_json(data)
    except ValidationError:
        return None


VARIANT_PARAMS_RULE: Final = SidecarRule(
    path_of=variant_params_path, merge=merge_variant_params
)
"""How a variant's ``params.json`` is named and rebuilt from its records."""
