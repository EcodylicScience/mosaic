"""A recipe that tracks videos over a dataset without any is refused.

``pipeline submit`` reports it as it reports every classified error, and ``pipeline
run`` exits with the code of a refusal.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.tracking import register_ops
from tests.helpers import TREX_STEP, dataset_of_cameras, recipe_of

register_ops()


@pytest.mark.parametrize(("verb", "code"), [("submit", 1), ("run", REFUSED_EXIT_CODE)])
def test_nothing_to_track_is_refused(tmp_path: Path, verb: str, code: int) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {})
    recipe = tmp_path / "tracking.recipe.json"
    _ = recipe.write_text(recipe_of(TREX_STEP).model_dump_json())
    command = ["pipeline", verb, "--recipe", f"@{recipe}"]

    result = CliRunner().invoke(
        app, [*command, "--manifest", str(ds.manifest_path), "--json"]
    )

    assert result.exit_code == code, result.output
    assert "the dataset has no indexed media" in result.output
