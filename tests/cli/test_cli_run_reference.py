"""``mosaic run`` of a definition whose params name the run of another definition.

A job of ``mosaic run --json`` states the reference in ``--params`` and names
the version by ``def:<name>@<digest>``. The attempt takes the run id that a plan
of the same step gives.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.graph import Recipe, plan_pipeline
from mosaic.core.pipeline.index import feature_index, feature_index_path
from tests.helpers import (
    BOUTS_NAME,
    BOUTS_SOURCE,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    IN_BOUT_STORAGE,
    defined_dataset,
    invoke_json,
)

pytestmark = pytest.mark.usefixtures("fresh_definitions")


def test_a_pinned_definition_with_a_reference_runs_under_the_planned_run_id(
    tmp_path: Path,
) -> None:
    ds = defined_dataset(
        tmp_path, {BOUTS_NAME: BOUTS_SOURCE, IN_BOUT_NAME: IN_BOUT_SOURCE}
    )
    manifest = str(ds.manifest_path)
    bouts = invoke_json(
        ["run", "--feature", f"def:{BOUTS_NAME}", "--manifest", manifest, "--json"]
    )
    slug = f"def:{IN_BOUT_NAME}@{hashlib.sha256(IN_BOUT_SOURCE.encode()).hexdigest()}"
    params = {"bouts": {"feature": bouts["feature"], "run_id": bouts["run_id"]}}
    step = {
        "id": "d",
        "type": "feature",
        "feature": slug,
        "inputs": ["tracks"],
        "params": params,
    }
    recipe = Recipe.model_validate({"schema_version": 1, "steps": [step]})
    planned = plan_pipeline(ds, recipe).step("d").run_id
    # The bare name now runs another version, so only the digest gives the plan's.
    _ = define_feature(ds, IN_BOUT_NAME, IN_BOUT_SOURCE + "# A second version.\n")

    payload = invoke_json(
        [
            *("run", "--feature", slug, "--manifest", manifest, "--json"),
            *("--params", json.dumps(params)),
        ]
    )

    assert payload["run_id"] == planned
    rows = feature_index(feature_index_path(ds, IN_BOUT_STORAGE)).read()
    assert set(rows["run_id"]) == {planned}
    cells = [str(cell) for cell in rows["consumed_param_runs"]]
    assert len(cells) == 2 and all(cell.startswith("bouts=") for cell in cells)
    table = pd.read_parquet(
        ds.get_root("features") / IN_BOUT_STORAGE / str(planned) / "g__s1.parquet"
    )
    assert table["in_bout"].any() and not table["in_bout"].all()
