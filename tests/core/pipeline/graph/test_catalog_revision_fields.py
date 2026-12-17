"""The catalog entry's ``revision_fields``: which labels fields read scoring revisions.

A class that declares the ``behavior`` root in ``consumed_roots`` reads revisions on
every field that takes the ground-truth form, and any other class reads none, so an
editor offers the revisions form only where the toolkit reads it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
from pydantic import Field

from mosaic.behavior.feature_library.label_predictions import PredictionsLabelsSource
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.definitions.scope import (
    definition_scope,
    definition_sidecar_for_slug,
)
from mosaic.core.pipeline.graph import editor_catalog
from mosaic.core.pipeline.graph.wire import CatalogEntry
from mosaic.core.pipeline.types.labels import GroundTruthLabelsSource
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    LabelsClassifier,
    defined_dataset,
    registered_features,
)


class _RevisionReader(LabelsClassifier):
    """A reader that declares the ``behavior`` root."""

    name = "catalog-revision-reader"
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)


class _RootlessReader(LabelsClassifier):
    """The same reader without the root."""

    name = "catalog-rootless-reader"


class _TwoFieldReader(_RevisionReader):
    """A reader with two ground-truth fields and a predictions field."""

    name = "catalog-two-field-reader"

    class Params(LabelsClassifier.Params):
        second: GroundTruthLabelsSource | None = None
        predicted: PredictionsLabelsSource = Field(
            default_factory=PredictionsLabelsSource
        )


_CLASSES: Final = (_RevisionReader, _RootlessReader, _TwoFieldReader)


@pytest.fixture
def registered() -> Iterator[dict[str, CatalogEntry]]:
    """The built-in entries of the test classes, which are registered for one test."""
    with registered_features(*_CLASSES):
        yield {entry.name: entry for entry in editor_catalog().entries}


def test_a_class_that_declares_the_root_lists_its_labels_field(
    registered: dict[str, CatalogEntry],
) -> None:
    entry = registered[_RevisionReader.name]

    assert entry.ground_truth_fields == ("labels",)
    assert entry.revision_fields == ("labels",)


def test_a_class_without_the_root_lists_no_revision_field(
    registered: dict[str, CatalogEntry],
) -> None:
    entry = registered[_RootlessReader.name]

    assert entry.ground_truth_fields == ("labels",)
    assert entry.revision_fields == ()


def test_the_root_lists_every_ground_truth_field_and_no_other(
    registered: dict[str, CatalogEntry],
) -> None:
    entry = registered[_TwoFieldReader.name]

    assert entry.ground_truth_fields == ("labels", "second")
    assert entry.revision_fields == entry.ground_truth_fields


def test_a_revision_field_is_a_ground_truth_field_of_the_catalog(
    registered: dict[str, CatalogEntry],
) -> None:
    for entry in registered.values():
        assert set(entry.revision_fields) <= set(entry.ground_truth_fields), entry.name


DEFINITION_NAME: Final = "catalog-revision-definition"
READING_SOURCE: Final = MINIMAL_SOURCE.replace(
    f'name = "{MINIMAL_NAME}"', f'name = "{DEFINITION_NAME}"'
).replace("consumed_roots = ()", f'consumed_roots = ("{BEHAVIOR_ROOT}",)')
"""A definition that declares the root. It cannot hold a ground-truth field."""


def test_a_definition_that_declares_the_root_lists_no_field_it_cannot_hold(
    tmp_path: Path,
) -> None:
    """A definition may not type a field ``GroundTruthLabelsSource``, so it lists none."""
    dataset = defined_dataset(tmp_path, {DEFINITION_NAME: READING_SOURCE})

    with definition_scope(dataset, load=False):
        entries = {entry.name: entry for entry in editor_catalog().entries}
        sidecar = definition_sidecar_for_slug(f"def:{DEFINITION_NAME}")

    assert sidecar is not None
    assert sidecar.flags.consumed_roots == (BEHAVIOR_ROOT,)
    entry = entries[f"def:{DEFINITION_NAME}"]
    assert entry.ground_truth_fields == ()
    assert entry.revision_fields == ()
