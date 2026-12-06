"""``--labels-run-id KIND=VARIANT`` on ``mosaic pipeline plan``, ``submit`` and ``run``.

The flag names the labels variant of one kind that each feature step reading
that kind reads. Over a dataset where one entry holds two labeled variants, a
recipe cannot choose, and the request answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import PlanWire, load_request
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from tests.helpers import (
    LABELS_VARIANT,
    add_alternating_labels,
    calms21_dataset,
    invoke_json,
    tree_snapshot,
)

runner = CliRunner()

FIRST = LABELS_VARIANT
SECOND = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"
ENTRIES = {("train", "s1"): 40, ("train", "s2"): 30}

RECIPE = {
    "schema_version": 1,
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "labeled",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": "speed"}],
            "params": {
                "labels": {"kind": "behavior"},
                "n_total": 12,
                "test_fraction": 0.0,
            },
        },
    ],
}


@pytest.fixture
def two_variants(tmp_path: Path) -> Dataset:
    """Every entry holds two labeled behavior variants."""
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 40, "s2": 30}}}, seed=3, n_classes=2
    )
    _ = ds.convert_all_tracks()
    add_alternating_labels(ds, FIRST, ENTRIES, first_class=0)
    add_alternating_labels(ds, SECOND, ENTRIES, first_class=1)
    return ds


def _args(verb: str, ds: Dataset, tmp_path: Path, *extra: str) -> list[str]:
    path = tmp_path / "recipe.json"
    _ = path.write_text(json.dumps(RECIPE), encoding="utf-8")
    return [
        "pipeline",
        verb,
        "--recipe",
        f"@{path}",
        "--manifest",
        str(ds.manifest_path),
        *extra,
        "--json",
    ]


def test_plan_with_a_variant_resolves_and_writes_nothing(
    two_variants: Dataset, tmp_path: Path
) -> None:
    before = tree_snapshot(two_variants.base_dir)

    named = invoke_json(
        _args("plan", two_variants, tmp_path, "--labels-run-id", f"behavior={SECOND}")
    )
    other = invoke_json(
        _args("plan", two_variants, tmp_path, "--labels-run-id", f"behavior={FIRST}")
    )

    assert tree_snapshot(two_variants.base_dir) == before
    assert named["fingerprint"] != other["fingerprint"]
    assert [step.step for step in PlanWire.model_validate(named).steps] == [
        "speed",
        "labeled",
    ]


def test_plan_without_a_variant_is_refused_by_name(
    two_variants: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(app, _args("plan", two_variants, tmp_path))

    assert result.exit_code == 1
    envelope = json.loads(result.stdout)
    assert envelope["reason"] == "variant_ambiguous"
    assert "--labels-run-id behavior=<variant>" in envelope["message"]


def test_submit_records_the_variant_the_plan_named(
    two_variants: Dataset, tmp_path: Path
) -> None:
    flag = ("--labels-run-id", f"behavior={SECOND}")
    planned = invoke_json(_args("plan", two_variants, tmp_path, *flag))

    submitted = invoke_json(
        _args(
            "submit",
            two_variants,
            tmp_path,
            *flag,
            "--expect-plan",
            str(planned["fingerprint"]),
        )
    )

    request = load_request(two_variants.base_dir, str(submitted["request_id"]))
    assert request.labels_run_ids == {"behavior": SECOND}
    assert submitted["plan_fingerprint"] == planned["fingerprint"]


def test_submit_without_a_variant_is_refused_by_name(
    two_variants: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(app, _args("submit", two_variants, tmp_path))

    assert result.exit_code == 1
    assert json.loads(result.stdout)["reason"] == "variant_ambiguous"
    assert not (two_variants.base_dir / ".mosaic" / "pipelines").exists()


def test_run_with_a_variant_runs_both_steps(
    two_variants: Dataset, tmp_path: Path
) -> None:
    done = invoke_json(
        _args("run", two_variants, tmp_path, "--labels-run-id", f"behavior={FIRST}")
    )

    request = load_request(two_variants.base_dir, str(done["request_id"]))
    assert request.labels_run_ids == {"behavior": FIRST}


def test_run_without_a_variant_exits_with_the_refusal_code(
    two_variants: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(app, _args("run", two_variants, tmp_path))

    assert result.exit_code == REFUSED_EXIT_CODE
    assert json.loads(result.stdout)["reason"] == "variant_ambiguous"


@pytest.mark.parametrize("token", ["behavior", "=x", "behavior=", f"{FIRST}"])
def test_a_token_that_is_not_kind_equals_variant_is_a_usage_error(
    two_variants: Dataset, tmp_path: Path, token: str
) -> None:
    result = runner.invoke(
        app, _args("plan", two_variants, tmp_path, "--labels-run-id", token)
    )

    assert result.exit_code == 2
    assert "KIND=VARIANT" in result.output


def test_a_kind_named_twice_is_a_usage_error(
    two_variants: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        _args(
            "plan",
            two_variants,
            tmp_path,
            "--labels-run-id",
            f"behavior={FIRST}",
            "--labels-run-id",
            f"behavior={SECOND}",
        ),
    )

    assert result.exit_code == 2
    assert "twice" in result.output


def test_run_of_a_request_refuses_a_variant(
    two_variants: Dataset, tmp_path: Path
) -> None:
    """A request records its variants at submit."""
    submitted = invoke_json(
        _args(
            "submit",
            two_variants,
            tmp_path,
            "--labels-run-id",
            f"behavior={FIRST}",
        )
    )

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--manifest",
            str(two_variants.manifest_path),
            "--request",
            str(submitted["request_id"]),
            "--labels-run-id",
            f"behavior={FIRST}",
        ],
    )

    assert result.exit_code == 1
    assert "--labels-run-id" in result.output
    assert "not used with --request" in result.output
