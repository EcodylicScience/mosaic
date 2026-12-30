"""``mosaic run`` of a feature that reads several cameras."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from tests.helpers import (
    VIEWS_FEATURE,
    ViewsFeature,
    camera_variants,
    make_dataset,
    registered_features,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def views_feature() -> Generator[None]:
    with registered_features(ViewsFeature):
        yield


def _run(ds: Dataset, *flags: str) -> Result:
    """``mosaic run`` of the views feature over the two cameras of one entry."""
    views = camera_variants(ds, ("g", "x"))
    return runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(ds.manifest_path),
            "--feature",
            VIEWS_FEATURE,
            "--params",
            json.dumps({"views": views}),
            "--json",
            *flags,
        ],
    )


def test_a_views_feature_runs_without_inputs(tmp_path: Path) -> None:
    result = _run(make_dataset(tmp_path / "ds"))

    assert result.exit_code == 0, result.output


def test_inputs_beside_views_are_refused(tmp_path: Path) -> None:
    result = _run(make_dataset(tmp_path / "ds"), "--inputs", '["tracks"]')

    assert result.exit_code != 0
    assert "takes no inputs beside them" in result.output
