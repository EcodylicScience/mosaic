"""A step that only bound steps read is unread, and nothing runs it.

A bound step is the run it names and reads nothing above it. A step whose every
child is bound, or unread in turn, is therefore read by no step that runs. The
plan marks it ``unread``, the request does not list its run as computed, and a
driver, a queue attempt and a settle record it finished without computing
anything. A step without children is a result of its own and a step that any
unbound step reads stays read.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    BoundRef,
    Recipe,
    StepRefused,
    computed_runs,
    execute_step,
    plan_pipeline,
    plan_wire,
    request_rollup,
    request_status_wire,
    run_pipeline,
    run_request,
    submit_request,
)
from mosaic.core.pipeline.graph.settle import settle_step
from mosaic.core.pipeline.graph.subset import ProbeSubset
from mosaic.core.pipeline.graph.topo import unread_steps
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    add_tracks_variant,
    invoke_json,
    make_dataset,
    run_speed,
)

SPEED_STORAGE = "speed-angvel__from__tracks"
VARIANT = "convert-trex.0.2-1111111111"


def _speed(step_id: str, step_size: int, *after: str) -> dict[str, object]:
    step: dict[str, object] = {
        "id": step_id,
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "params": {"step_size": step_size},
    }
    if after:
        step["after"] = list(after)
    return step


def _recipe() -> Recipe:
    """Two ancestors of a bound step, a step beside them that also reads, and leaves.

    ``root`` and ``pre`` lie above ``speed`` alone. ``shared`` lies above
    ``speed`` and above ``reader``, which no bind stands in front of. ``solo``
    has no children. ``templates`` reads ``speed``.
    """
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "ancestors of a bound step",
            "steps": [
                _speed("root", 5),
                _speed("pre", 2, "root"),
                _speed("shared", 6),
                {**_speed("speed", 1, "pre", "shared"), "params": {}},
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": 4},
                },
                _speed("reader", 7, "shared"),
                _speed("solo", 8),
            ],
        }
    )


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


def _bind(dataset: Dataset) -> dict[str, BoundRef]:
    older = run_speed(dataset, 3)
    return {"speed": BoundRef(feature=SPEED_STORAGE, run_id=older)}


def _speed_runs(dataset: Dataset) -> list[str]:
    root = dataset.get_root("features") / SPEED_STORAGE
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def test_a_step_with_only_bound_children_is_unread_and_its_ancestors_with_it() -> None:
    recipe = _recipe()

    assert unread_steps(recipe, {"speed"}) == {"root", "pre"}


def test_a_recipe_without_binds_has_no_unread_step() -> None:
    assert unread_steps(_recipe(), ()) == frozenset()


def test_a_step_read_by_a_bound_step_and_an_unbound_step_stays_read() -> None:
    assert "shared" not in unread_steps(_recipe(), {"speed"})


def test_a_step_without_children_is_read() -> None:
    assert "solo" not in unread_steps(_recipe(), {"speed"})


def test_a_pinned_step_keeps_its_ancestors_read() -> None:
    """A pin is not a bind: only ``bind`` stands between a step and its readers."""
    assert unread_steps(_recipe(), set()) == frozenset()


def test_the_plan_marks_the_unread_steps(tracked: Dataset) -> None:
    plan = plan_pipeline(tracked, _recipe(), bind=_bind(tracked))

    assert {planned.step_id for planned in plan.steps if planned.unread} == {
        "root",
        "pre",
    }


def test_the_runs_a_request_computes_leave_out_the_unread_steps(
    tracked: Dataset,
) -> None:
    submitted = submit_request(tracked, _recipe(), bind=_bind(tracked))

    computed = {run.step for run in computed_runs(submitted.plan)}

    assert computed == {"shared", "reader", "solo", "templates"}


def test_an_unread_step_is_unrun_work_to_no_one_in_the_plan(tracked: Dataset) -> None:
    plan = plan_pipeline(tracked, _recipe(), bind=_bind(tracked))

    assert {planned.step_id for planned in plan.pending} == {
        "shared",
        "reader",
        "solo",
        "templates",
    }


def test_the_plan_wire_carries_the_marker_and_asks_nothing_of_an_unread_step(
    tracked: Dataset,
) -> None:
    wire = plan_wire(plan_pipeline(tracked, _recipe(), bind=_bind(tracked)))

    steps = {step.step: step for step in wire.steps}
    assert {name for name, step in steps.items() if step.unread} == {"root", "pre"}
    assert (steps["root"].asked, steps["pre"].asked) == (0, 0)
    assert steps["shared"].asked > 0
    assert not steps["speed"].unread


def test_an_unbound_plan_wire_marks_no_step(tracked: Dataset) -> None:
    wire = plan_wire(plan_pipeline(tracked, _recipe()))

    assert not any(step.unread for step in wire.steps)


def test_the_in_process_driver_settles_an_unread_step_without_computing_it(
    tracked: Dataset,
) -> None:
    bind = _bind(tracked)
    submitted = submit_request(tracked, _recipe(), bind=bind)
    plan = submitted.plan
    expected = sorted(
        [bind["speed"].run_id]
        + [str(plan.step(step_id).run_id) for step_id in ("shared", "reader", "solo")]
    )

    done = run_pipeline(tracked, _recipe(), request=submitted.request)

    states = {outcome.step_id: outcome.state for outcome in done.outcomes}
    assert (states["root"], states["pre"]) == ("unread", "unread")
    assert states["shared"] == states["reader"] == states["solo"] == "ran"
    assert states["templates"] == "ran"
    assert _speed_runs(tracked) == expected
    record = read_run(
        run_log_dir(tracked.base_dir), submitted.request.execution_of("pre")
    )
    assert record is not None
    assert (record["status"], record["run_id"], record["cache_hit"]) == (
        "finished",
        "",
        True,
    )
    assert request_rollup(tracked.base_dir, submitted.request).status == "finished"


def test_the_request_driver_starts_no_process_for_an_unread_step(
    tracked: Dataset,
) -> None:
    bind = _bind(tracked)
    submitted = submit_request(tracked, _recipe(), bind=bind)
    plan = submitted.plan
    expected = sorted(
        [bind["speed"].run_id]
        + [str(plan.step(step_id).run_id) for step_id in ("shared", "reader", "solo")]
    )

    done = run_request(tracked, submitted.request)

    assert done.status == "finished"
    assert set(done.ran) == {"shared", "reader", "solo", "templates"}
    assert {"root", "pre", "speed"} <= set(done.skipped)
    log = done.log_path.read_text()
    assert "step root" not in log
    assert "step pre" not in log
    assert _speed_runs(tracked) == expected
    status = request_status_wire(tracked.base_dir, submitted.request)
    assert status.status == "finished"


def test_a_queue_attempt_of_an_unread_step_settles_it(tracked: Dataset) -> None:
    request = submit_request(tracked, _recipe(), bind=_bind(tracked)).request
    before = _speed_runs(tracked)

    outcome = execute_step(tracked, request, "root")

    assert (outcome.state, outcome.run_id) == ("unread", "")
    assert not outcome.diverged
    assert _speed_runs(tracked) == before


def test_a_settle_only_attempt_records_an_unread_step(tracked: Dataset) -> None:
    request = submit_request(tracked, _recipe(), bind=_bind(tracked)).request

    settled = settle_step(tracked, request, "pre", owner="")

    assert settled.settle.outcome == "settled"
    assert settled.settle.state == "unread"
    assert settled.entries_to_compute == 0
    record = read_run(run_log_dir(tracked.base_dir), request.execution_of("pre"))
    assert record is not None
    assert record["status"] == "finished"


def test_the_run_command_reports_an_unread_step_as_a_cache_hit(
    tracked: Dataset,
) -> None:
    request = submit_request(tracked, _recipe(), bind=_bind(tracked)).request

    payload = invoke_json(
        [
            "run",
            "-m",
            str(tracked.manifest_path),
            "--graph-request",
            request.request_id,
            "--step",
            "root",
            "--execution-id",
            request.execution_of("root"),
            "--json",
        ]
    )

    assert (payload["state"], payload["cache_hit"], payload["run_id"]) == (
        "unread",
        True,
        "",
    )


def test_an_unread_step_runs_no_subset(tracked: Dataset) -> None:
    request = submit_request(tracked, _recipe(), bind=_bind(tracked)).request

    with pytest.raises(StepRefused) as refused:
        _ = execute_step(
            tracked, request, "root", execution_id="PROBE", subset=ProbeSubset(count=2)
        )

    assert refused.value.reason == "subset_refused"
    assert refused.value.detail["cause"] == "unread"


def test_a_step_that_a_bound_step_and_an_unbound_step_read_still_runs(
    tracked: Dataset,
) -> None:
    request = submit_request(tracked, _recipe(), bind=_bind(tracked)).request

    outcome = execute_step(tracked, request, "shared")

    assert outcome.state == "ran"


def test_an_unbound_request_runs_every_step(tracked: Dataset) -> None:
    submitted = submit_request(tracked, _recipe())

    done = run_pipeline(tracked, _recipe(), request=submitted.request)

    assert {outcome.state for outcome in done.outcomes} == {"ran"}
    assert len(done.outcomes) == 7
