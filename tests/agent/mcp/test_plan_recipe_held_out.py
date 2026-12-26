"""``plan_recipe`` on a dataset with roles: the held-out guard and ``assume_added``.

The guard's findings travel as ordinary problems and cautions, and ``assume_added``
adds cautions only, because the tool's output schema has no room for a field.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.outputs import PlanPage
from mosaic.agent.mcp.spec import call_tool
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from tests.helpers import (
    RecordingStarter,
    as_source_rows,
    calms21_dataset,
    converted_read_dataset,
    read_raw_file,
    registered_read_converters,
    without_column_cautions,
)

RECIPE: dict[str, JsonValue] = {
    "schema_version": 1,
    "name": "held-out",
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
    ],
}
TRAIN_ONLY: dict[str, JsonValue] = {"templates": {"groups": ["train"]}}


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    return ds


@pytest.fixture
def backend(dataset: Dataset) -> LocalBackend:
    return LocalBackend(
        [dataset.manifest_path], warm=False, start_driver=RecordingStarter()
    )


def _plan(backend: LocalBackend, dataset: Dataset, **arguments: object) -> PlanPage:
    answered = call_tool(
        backend,
        "plan_recipe",
        {"dataset": dataset.manifest.uuid, "recipe": RECIPE, **arguments},
    )
    assert isinstance(answered, PlanPage), answered
    return answered


def test_a_fit_over_the_test_group_is_a_problem_the_plan_shows(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plan = _plan(backend, dataset)

    assert [(problem.step, problem.where) for problem in plan.problems] == [
        ("templates", "scope")
    ]
    assert "'test' (test)" in plan.problems[0].message
    cautions = without_column_cautions(plan.cautions)
    assert [caution.where for caution in cautions] == ["scope"]
    assert "'test' (test), 'train' (train)" in cautions[0].message


def test_the_fit_scoped_to_the_train_group_has_no_problem(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plan = _plan(backend, dataset, step_entries=TRAIN_ONLY)

    assert plan.problems == ()


def test_assume_added_reports_through_the_cautions_and_changes_nothing_else(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plain = _plan(backend, dataset, step_entries=TRAIN_ONLY)
    assumed = _plan(
        backend, dataset, step_entries=TRAIN_ONLY, assume_added=["later", "latest"]
    )

    assert assumed.fingerprint == plain.fingerprint
    assert assumed.steps == plain.steps
    assert assumed.problems == plain.problems
    [extra] = [c for c in assumed.cautions if c.where == "assume_added"]
    assert extra.message == (
        "if groups 'later', 'latest' joined, no step's run would change"
    )


def test_assume_added_names_the_refit_of_an_unscoped_fit(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plan = _plan(backend, dataset, entries={"groups": ["train"]}, assume_added=["x"])

    [extra] = [c for c in plan.cautions if c.where == "assume_added"]
    assert extra.message == ("if group 'x' joined, no step's run would change")
    named = _plan(
        backend, dataset, entries={"groups": ["train", "x"]}, assume_added=["x"]
    )
    [taken] = [c for c in named.cautions if c.where == "assume_added"]
    assert taken.message == ("if group 'x' joined, these steps would refit: templates")


def test_assume_added_is_refused_past_its_cap(
    backend: LocalBackend, dataset: Dataset
) -> None:
    answered = call_tool(
        backend,
        "plan_recipe",
        {
            "dataset": dataset.manifest.uuid,
            "recipe": RECIPE,
            "assume_added": [f"g{index}" for index in range(17)],
        },
    )

    assert isinstance(answered, ErrorEnvelope)


def test_roles_set_after_the_server_started_are_seen(tmp_path: Path) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = ds.convert_all_tracks()
    backend = LocalBackend(
        [ds.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    assert _plan(backend, ds).problems == ()

    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])

    plan = _plan(backend, ds)
    assert [(problem.step, problem.where) for problem in plan.problems] == [
        ("templates", "scope")
    ]


def test_a_plan_over_an_assumed_group_alone_is_answered(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plan = _plan(
        backend, dataset, entries={"groups": ["later"]}, assume_added=["later"]
    )

    assert plan.problems == ()


def test_the_cautions_state_what_tracks_that_are_not_stored_cost(
    tmp_path: Path,
) -> None:
    with registered_read_converters():
        ds = converted_read_dataset(tmp_path / "ds", ("s1", "s2"))
        as_source_rows(ds)
        read_raw_file(ds, "s2").unlink()
        backend = LocalBackend(
            [ds.manifest_path], warm=False, start_driver=RecordingStarter()
        )

        plan = _plan(backend, ds)

    messages = [c.message for c in plan.cautions if c.where == "tracks"]
    assert any("at least once per entry" in m for m in messages)
    assert any("1 entry cannot be read now" in m for m in messages)
    assert any("--store table" in m for m in messages)
    (first, _) = plan.steps
    assert not {"unreachable", "tracks_reads", "converted_bytes"} & set(
        first.model_dump()
    )
