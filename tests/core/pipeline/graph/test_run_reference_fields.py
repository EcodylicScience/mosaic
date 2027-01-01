"""Which params fields of a step are run-reference sites.

A feature names a run through a ``Result``, ``ArtifactSpec`` or ``CameraViews``
field, or a labels field through a label kind. A ``def:`` definition names one
through its ``model`` alone. A bare ``str`` field of a feature holds a column
name, a mode, a path or free text, so it is no reference site. An op names a model
by a bare identifier, so there a ``str`` field stays one. One rule in
``resolve.py`` answers for cleanup, validation and the editor catalog.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph import (
    Recipe,
    check_recipe,
    editor_catalog,
    params_reference_site,
)
from mosaic.core.pipeline.graph.resolve import run_reference_fields
from tests.helpers import (
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    defined_dataset,
    forget_imported_definitions,
    imported_definitions,
)

type Document = dict[str, object]

CATALOG_REFERENCE_FIELDS: Final[dict[str, dict[str, str]]] = {
    "align-views": {"views": "views"},
    "arhmm": {"model": "result"},
    "calibrate-probabilities": {"labels": "labels"},
    "evaluate-labels": {"labels": "labels", "label_map": "result"},
    "event-response": {"labels": "labels"},
    "extract-labeled-templates": {"labels": "labels"},
    "extract-templates": {"pair_filter": "result"},
    "feral": {"templates": "result", "labels": "labels", "model": "result"},
    "fit-label-map": {"labels": "labels"},
    "global-identity-dinov2-temporal": {"model": "result"},
    "global-identity-embedding": {"model": "result"},
    "global-identity-model": {"model": "result"},
    "global-kmeans": {
        "templates": "result",
        "model": "result",
        "pair_filter": "result",
    },
    "global-scaler": {"templates": "result", "model": "result"},
    "global-tsne": {"templates": "result", "model": "result"},
    "global-ward": {"templates": "result", "model": "result", "pair_filter": "result"},
    "id-tag-columns": {"labels": "labels"},
    "kpms": {"model": "result"},
    "label-predictions": {"predictions": "labels"},
    "label-statistics": {"labels": "labels"},
    "lightning-action": {"templates": "result", "model": "result", "labels": "labels"},
    "local-order-metrics": {"body_scale": "result"},
    "multi-head-classifier": {
        "templates": "result",
        "model": "result",
        "labels": "labels",
    },
    "orientation-rel": {"scale": "result"},
    "overlay": {"labels": "labels"},
    "pair-posedistance-pca": {"model": "result"},
    "probability-ensemble": {"labels": "labels", "decision_threshold": "result"},
    "scale-to-bl": {"body_length": "result"},
    "sequence-classifier": {
        "templates": "result",
        "model": "result",
        "init_from": "result",
        "labels": "labels",
    },
    "smooth-probabilities": {"decision_threshold": "result"},
    "temporal-stack": {"pair_filter": "result"},
    "tune-threshold": {"labels": "labels"},
    "vame": {"model": "result"},
    "xgboost": {"templates": "result", "model": "result"},
}
"""The catalog's ``reference_fields`` of every registered feature that has any."""


def _feature_entries() -> dict[str, dict[str, str]]:
    return {
        entry.name: dict(entry.reference_fields)
        for entry in editor_catalog().entries
        if entry.type == "feature"
    }


def test_the_catalog_lists_the_reference_fields_of_every_registered_feature() -> None:
    """A new ``str`` field of a feature cannot change this set unnoticed."""
    found = _feature_entries()

    assert {name: fields for name, fields in found.items() if fields} == (
        CATALOG_REFERENCE_FIELDS
    )


def test_the_cleanup_reads_the_result_fields_of_every_registered_feature() -> None:
    expected = {
        name: frozenset(
            field for field, kind in fields.items() if kind in ("result", "views")
        )
        for name, fields in CATALOG_REFERENCE_FIELDS.items()
    }
    found = {name: run_reference_fields(name) for name in _feature_entries()}

    assert {name: fields for name, fields in found.items() if fields} == {
        name: fields for name, fields in expected.items() if fields
    }


def test_a_definitions_reference_field_is_read_without_importing_it(
    tmp_path: Path,
) -> None:
    ds = defined_dataset(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    forget_imported_definitions()

    with definition_scope(ds, load=False):
        found = run_reference_fields(f"def:{IN_BOUT_NAME}")

    assert "bouts" in found
    assert not imported_definitions()


def test_a_column_name_field_is_no_run_reference_site() -> None:
    assert run_reference_fields("speed-angvel") == frozenset()
    assert params_reference_site("feature", "speed-angvel", "segment_col") == (
        "unsupported"
    )


def test_an_op_names_a_model_by_a_bare_identifier() -> None:
    entries = {
        entry.name: entry.reference_fields
        for entry in editor_catalog().entries
        if entry.type == "op"
    }

    assert entries["predict-frames"]["model"] == "identifier"
    assert params_reference_site("op", "predict-frames", "model") == "identifier"


@pytest.mark.parametrize(
    ("feature", "field"),
    [("speed-angvel", "segment_col"), ("body-length", "column")],
)
def test_a_step_reference_in_a_features_str_field_is_refused(
    feature: str, field: str
) -> None:
    document: Document = {
        "steps": [
            {
                "id": "upstream",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": ["tracks"],
            },
            {
                "id": "reader",
                "type": "feature",
                "feature": feature,
                "inputs": ["tracks"],
                "params": {field: {"step": "upstream"}},
            },
        ]
    }

    found = [
        problem
        for problem in check_recipe(Recipe.model_validate(document))
        if problem.where == f"params.{field}"
    ]

    assert len(found) == 1
    assert "plain value" in found[0].message
