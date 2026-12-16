"""``mosaic pipeline run --json`` names the steps that lost entries and the entries."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel, TypeAdapter
from typer.testing import CliRunner

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.graph import Request
from mosaic.core.pipeline.graph import run as run_module
from mosaic.runlog import JsonlRunLog, run_log_path
from tests.helpers import (
    add_tracks_variant,
    invoke_json,
    make_dataset,
    speed_recipe_stepping,
)

VARIANT = "convert-trex.0.2-1111111111"

runner = CliRunner()


class FailedEntryPayload(BaseModel):
    key: str
    error: dict[str, object] | None


class PartialStepPayload(BaseModel):
    step: str
    execution_id: str
    run_id: str
    entries_failed: int
    failed_entries: list[FailedEntryPayload]
    failed_entries_has_more: bool


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


@pytest.fixture
def recipe(tmp_path: Path) -> str:
    path = tmp_path / "speed.recipe.json"
    _ = path.write_text(speed_recipe_stepping(2).model_dump_json())
    return f"@{path}"


def _manifest(dataset: Dataset) -> list[str]:
    return ["--manifest", str(dataset.manifest_path)]


def _run_recipe(dataset: Dataset, recipe: str) -> list[str]:
    return ["pipeline", "run", "--recipe", recipe, *_manifest(dataset), "--json"]


def _run_request(dataset: Dataset, recipe: str) -> list[str]:
    submitted = invoke_json(
        ["pipeline", "submit", "--recipe", recipe, *_manifest(dataset), "--json"]
    )
    return [
        "pipeline",
        "run",
        "--request",
        str(submitted["request_id"]),
        *_manifest(dataset),
        "--json",
    ]


def _fail_the_first_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    real_apply = SpeedAngvel.apply
    calls: list[int] = []

    def apply_failing_once(self: SpeedAngvel, df: pd.DataFrame) -> pd.DataFrame:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("no usable frames")
        return real_apply(self, df)

    monkeypatch.setattr(SpeedAngvel, "apply", apply_failing_once)


def _lose_an_entry_after_each_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record one lost entry in the run-log of every step process that ends.

    A request's driver starts each step as a process of its own, which a patched
    feature does not reach, so the loss is written into the finished attempt before
    the driver reads it.
    """
    real_recorded_status = run_module._recorded_status  # pyright: ignore[reportPrivateUsage]

    def recorded_status(ds: Dataset, request: Request, step_id: str) -> str:
        execution_id = request.execution_of(step_id)
        with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
            log.entry_failed(
                make_entry_key("", "seq_b"),
                json.dumps({"type": "ValueError", "message": "no usable frames"}),
            )
        return real_recorded_status(ds, request, step_id)

    monkeypatch.setattr(run_module, "_recorded_status", recorded_status)


_PARTIAL = TypeAdapter(list[PartialStepPayload])


def _assert_names_the_lost_entry(partial: object) -> None:
    (step,) = _PARTIAL.validate_python(partial)
    assert step.step == "speed"
    assert step.execution_id
    assert step.run_id
    assert step.entries_failed == 1
    assert step.failed_entries_has_more is False
    (entry,) = step.failed_entries
    assert entry.key.endswith(("seq_a", "seq_b"))
    assert entry.error is not None
    assert entry.error["message"] == "no usable frames"


@pytest.mark.parametrize("path", [_run_recipe, _run_request])
def test_a_request_that_lost_nothing_lists_no_partial_step(
    dataset: Dataset, recipe: str, path: Callable[[Dataset, str], list[str]]
) -> None:
    payload = invoke_json(path(dataset, recipe))

    assert payload["partial"] == []
    assert payload.get("verdict", "finished") == "finished"


def test_a_recipe_run_with_one_failing_entry_names_the_step_and_the_entry(
    dataset: Dataset, recipe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_the_first_entry(monkeypatch)

    result = runner.invoke(app, _run_recipe(dataset, recipe))

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [step["step"] for step in payload["steps"]] == ["speed"]
    _assert_names_the_lost_entry(payload["partial"])


def test_a_request_run_with_one_failing_entry_names_the_step_and_the_entry(
    dataset: Dataset, recipe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lose_an_entry_after_each_step(monkeypatch)

    result = runner.invoke(app, _run_request(dataset, recipe))

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["verdict"] == "partial"
    assert payload["status"] == "finished"
    assert payload["ran"] == ["speed"]
    _assert_names_the_lost_entry(payload["partial"])
