"""Fixtures of the recipe graph tests."""

from __future__ import annotations

import pytest

from mosaic.core.dataset import Dataset
from tests.helpers import OTHER_VARIANT, add_tracks_variant


@pytest.fixture
def two_variants(dataset: Dataset) -> Dataset:
    """Entry ``seq_a`` holds two variants of one schema family.

    A test module defines the ``dataset`` fixture this one extends.
    """
    add_tracks_variant(dataset, OTHER_VARIANT, "seq_a", std_format="mosaic_v1")
    return dataset
