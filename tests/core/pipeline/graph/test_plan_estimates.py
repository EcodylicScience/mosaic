"""What an estimated plan says of each step's rows, memory and time.

The rules that turn an earlier attempt into a figure read run-logs written by
hand, numbered so that a higher number is a newer attempt. The figures of a fit
and of a pinned reference come from real runs.
"""

from __future__ import annotations

import builtins
import io
import json
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline import input_size as footer_module
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.store import DefinitionReferenceMissing
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    Recipe,
    build_step_feature,
    plan_estimates,
    plan_pipeline,
    plan_wire,
    run_pipeline,
)
from mosaic.core.pipeline.graph import estimates as estimates_module
from mosaic.core.pipeline.graph import input_size as input_size_module
from mosaic.core.pipeline.graph import last_run
from mosaic.core.pipeline.graph.estimates import machine_text
from mosaic.core.pipeline.graph.wire import LastRunWire, StepEstimateWire
from mosaic.core.pipeline.input_size import read_entry_footers
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.types import Inputs, Result
from mosaic.core.scope import Scope
from mosaic.run_cost import RunCost, read_run_cost
from mosaic.runlog import MachineFacts, run_log_dir, run_log_path
from tests.helpers import (
    LONG_AGO,
    add_tracks_variant,
    calms21_dataset,
    chain_recipe,
    chain_with_sibling_recipe,
    converting_recipe,
    make_dataset,
    mark_as_source,
    run_speed,
    tree_snapshot,
    GLOBAL_NAME,
    GLOBAL_SOURCE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    add_track_sequences,
    defined_dataset,
    observed,
    step_params_digest,
    write_measured_run,
)

VARIANT: Final = "convert-trex.0.2-1111111111"
SIZES: Final = {"seq_a": 10, "seq_b": 30, "seq_c": 20, "seq_d": 20}
"""Each sequence's table length, in frames of two animals."""

SPEED_STORAGE: Final = "speed-angvel__from__tracks"
TEMPLATES_STORAGE: Final = "extract-templates__from__speed-angvel__from__tracks"
NO_CALCULATION: Final = "speed-angvel has no formula"
NO_EARLIER: Final = "no earlier run"
OTHER_ROWS: Final = (
    "no earlier run over the same frames and with the same overlap and join"
)
PROCESSOR: Final = "a processor"


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Four tables of different lengths, and nothing computed."""
    dataset = make_dataset(
        tmp_path / "tracked", uuid="00000000-0000-4000-8000-000000000001"
    )
    for sequence, n_rows in SIZES.items():
        _add(dataset, sequence, n_rows)
    return dataset


def _add(dataset: Dataset, sequence: str, n_rows: int = 10) -> None:
    add_tracks_variant(
        dataset, VARIANT, sequence, n_rows=n_rows, std_format="mosaic_v1"
    )


def _rows(dataset: Dataset, *sequences: str, inputs: str = "tracks") -> int:
    """The footer rows of the tracks of *sequences*."""
    source = "tracks" if inputs == "tracks" else Result(feature=inputs)
    manifest, _ = build_manifest(
        dataset,
        Inputs((source,)),
        Scope(entries=[("", sequence) for sequence in sequences or SIZES]),
    )
    return sum(read_entry_footers(entry).rows for entry in manifest.values())


def _step(
    step_id: str,
    feature: str,
    *,
    inputs: list[JsonValue] | None = None,
    params: dict[str, JsonValue] | None = None,
    after: list[JsonValue] | None = None,
) -> dict[str, JsonValue]:
    step: dict[str, JsonValue] = {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": inputs if inputs is not None else ["tracks"],
        "params": params or {},
    }
    if after:
        step["after"] = after
    return step


def _recipe(*steps: Mapping[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "estimated", "steps": [dict(s) for s in steps]}
    )


def _estimate(dataset: Dataset, plan: Plan, step_id: str = "speed") -> StepEstimateWire:
    return plan_estimates(dataset, plan).steps[step_id]


def _planned(dataset: Dataset, recipe: Recipe | None = None) -> Plan:
    return plan_pipeline(dataset, recipe or chain_recipe())


def _digest(dataset: Dataset, step_id: str = "speed") -> str:
    return step_params_digest(dataset, chain_recipe(), step_id)


def _log(
    dataset: Dataset,
    number: int,
    *,
    storage: str = SPEED_STORAGE,
    version: str = "0.3",
    digest: str | None,
    rows: int = 160,
    seconds: float = 2.0,
    batch: str = "",
    peak: int = 5_000_000,
    fit_seconds: float = 0.0,
    computed: bool = True,
    machine: dict[str, object] | None = None,
) -> str:
    return write_measured_run(
        dataset,
        number,
        storage=storage,
        version=version,
        digest=digest,
        rows=rows,
        seconds=seconds,
        batch=batch,
        peak=peak,
        fit_seconds=fit_seconds,
        computed=computed,
        machine=machine,
    )


def _cost(dataset: Dataset, execution_id: str) -> RunCost:
    cost = read_run_cost(run_log_dir(dataset.base_dir), execution_id)
    assert cost is not None
    return cost


def _fails(*_arguments: object, **_keywords: object) -> None:
    raise AssertionError("an unasked plan must not call this")


# --- the unasked plan ----------------------------------------------------


def test_an_unasked_plan_has_the_same_json_and_reads_no_size_and_no_log(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = run_feature(tracked, SpeedAngvel())
    _ = run_feature(
        tracked,
        SpeedAngvel(params={"step_size": 2}),
        scope=Scope(entries=[("", "seq_a"), ("", "seq_b")]),
    )
    # The estimates cannot be imported, and nothing that they read can be called.
    monkeypatch.setitem(sys.modules, estimates_module.__name__, None)
    for module, name in (
        (input_size_module, "step_entry_files"),
        (footer_module, "read_entry_footers"),
        (last_run, "read_run_log"),
        (last_run, "read_first_lines"),
    ):
        monkeypatch.setattr(module, name, _fails)

    plan = plan_pipeline(tracked, chain_with_sibling_recipe())

    # The wire of an unasked plan opens no file.
    with monkeypatch.context() as closed:
        closed.setattr(builtins, "open", _fails)
        closed.setattr(io, "open", _fails)
        closed.setattr(parquet_reader, "parse_footer", _fails)
        wire = plan_wire(plan)

    dumped = json.loads(wire.model_dump_json())
    assert dumped == UNASKED_PLAN
    assert all("estimate" not in step for step in dumped["steps"])


def test_an_estimated_plan_keeps_its_fingerprint_and_writes_nothing(
    tracked: Dataset,
) -> None:
    _ = _log(tracked, 1, digest=_digest(tracked))
    plan = _planned(tracked)
    before = tree_snapshot(tracked.base_dir)

    estimated = plan_wire(plan, estimates=plan_estimates(tracked, plan))

    assert tree_snapshot(tracked.base_dir) == before
    plain = plan_wire(plan)
    assert estimated.fingerprint == plain.fingerprint
    dumped = estimated.model_dump(mode="json")
    keys = [step.pop("estimate", None) is not None for step in dumped["steps"]]
    assert keys == [True, True]
    assert dumped == plain.model_dump(mode="json")


# --- which steps get the key, and their rows -----------------------------


def test_the_rows_are_those_of_the_entries_left(tracked: Dataset) -> None:
    _ = run_feature(
        tracked, SpeedAngvel(), scope=Scope(entries=[("", "seq_a"), ("", "seq_b")])
    )

    estimate = _estimate(tracked, _planned(tracked))

    assert estimate.rows == _rows(tracked, "seq_c", "seq_d") < _rows(tracked)


def test_each_step_that_computes_nothing_has_no_key(tracked: Dataset) -> None:
    older = run_speed(tracked, 3)
    every: list[Entry] = [("", sequence) for sequence in SIZES]
    bound = {"speed": BoundRef(feature=SPEED_STORAGE, run_id=older)}
    templates_bound = {
        "templates": BoundRef(feature=TEMPLATES_STORAGE, run_id="0.5-0000000000")
    }

    def keys(plan: Plan) -> set[str]:
        return set(plan_estimates(tracked, plan).steps)

    # Bound, and what reads it waits on nothing.
    plan = plan_pipeline(tracked, chain_recipe(), bind=bound)
    assert keys(plan) == {"templates"}
    assert plan_estimates(tracked, plan).steps["templates"].rows == _rows(
        tracked, inputs=SPEED_STORAGE
    )
    # Unread: the only step that reads speed is bound.
    plan = plan_pipeline(tracked, chain_recipe(), bind=templates_bound, refuse=False)
    assert keys(plan) == set()
    # Emptied: every entry quarantined.
    plan = plan_pipeline(tracked, chain_recipe(), quarantined=every)
    assert keys(plan) == set()
    # Complete, and then pinned.
    _ = run_pipeline(tracked, chain_recipe())
    plan = plan_pipeline(tracked, chain_recipe())
    assert keys(plan) == set()
    fitted = plan.step("templates").run_id
    assert fitted
    _add(tracked, "seq_e")
    plan = plan_pipeline(tracked, chain_recipe(), pins={"templates": fitted})
    assert keys(plan) == {"speed"}


def test_an_unknown_step_is_a_key_error(tracked: Dataset) -> None:
    with pytest.raises(KeyError):
        _ = plan_estimates(tracked, _planned(tracked), steps=["nowhere"])


def test_only_the_asked_steps_are_returned(tracked: Dataset) -> None:
    plan = _planned(tracked, chain_with_sibling_recipe())

    assert set(plan_estimates(tracked, plan, steps=["sibling"]).steps) == {"sibling"}
    assert plan_estimates(tracked, plan, steps=[]).steps == {}


def test_a_step_below_unfinished_work_has_no_rows_and_still_shows_its_last_run(
    tracked: Dataset,
) -> None:
    outcomes = run_pipeline(tracked, chain_recipe()).outcomes
    fitted = _cost(tracked, outcomes[-1].execution_id)
    _add(tracked, "seq_e")

    plan = _planned(tracked)
    estimate = _estimate(tracked, plan, "templates")

    reason = "it reads step 'speed', which still has work to do"
    assert plan.step("templates").coverage.present == frozenset()
    assert estimate.rows is None
    assert estimate.apply_seconds is None
    assert estimate.memory_reason == reason
    assert estimate.runtime_reason == reason
    assert estimate.last_run is not None
    assert estimate.last_run.run_id == fitted.run_id
    assert estimate.last_run.same_params
    assert estimate.fit_seconds == fitted.fit_seconds > 0


@pytest.mark.parametrize(
    ("digest", "said"),
    [
        pytest.param("same", "", id="the same settings"),
        pytest.param("another", "; the last run had other settings", id="other"),
        pytest.param(
            None, "; the last run's log records no settings", id="not recorded"
        ),
        pytest.param("unresolved", "", id="inputs that do not resolve"),
    ],
)
def test_a_waiting_step_says_of_settings_only_what_is_known(
    tracked: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    digest: str | None,
    said: str,
) -> None:
    recipe = _recipe(
        _step("speed", "speed-angvel"),
        _step("stack", "temporal-stack", inputs=[{"step": "speed"}]),
    )
    if digest in ("same", "unresolved"):
        recorded = step_params_digest(tracked, recipe, "stack")
    else:
        recorded = digest
    _ = _log(
        tracked,
        1,
        storage="temporal-stack__from__speed-angvel__from__tracks",
        version="0.9",
        digest=recorded,
    )
    plan = _planned(tracked, recipe)
    if digest == "unresolved":

        def unresolvable(*_: object, **__: object) -> None:
            raise ValueError("gone")

        monkeypatch.setattr(estimates_module, "resolve_references", unresolvable)

    estimate = _estimate(tracked, plan, "stack")

    waits = "it reads step 'speed', which still has work to do"
    assert estimate.memory_reason == waits
    assert estimate.runtime_reason == f"{waits}{said}"


def test_work_above_is_found_through_a_complete_step(tracked: Dataset) -> None:
    four = Scope(entries=[("", sequence) for sequence in SIZES])
    steps = (
        _step("speed", "speed-angvel"),
        _step("first", "temporal-stack", inputs=[{"step": "speed"}]),
        _step("second", "temporal-stack", inputs=[{"step": "first"}]),
    )
    _ = run_pipeline(tracked, _recipe(*steps[:2]))
    _add(tracked, "seq_e")

    plan = plan_pipeline(
        tracked,
        _recipe(*steps),
        step_scopes={"first": four, "second": four},
        refuse=False,
    )

    assert plan.step("first").is_complete
    assert not plan.step("speed").is_complete
    estimate = _estimate(tracked, plan, "second")
    assert estimate.memory_reason == (
        "it reads step 'speed', which still has work to do"
    )


def test_an_op_and_a_refused_step_give_reasons(tmp_path: Path) -> None:
    dataset = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 40}}}, seed=3, n_classes=2
    )
    converting = plan_pipeline(dataset, converting_recipe())

    op = _estimate(dataset, converting, "tracks")

    assert op.memory_reason == op.runtime_reason == "it is an op, which has no estimate"
    assert op.rows is None and op.last_run is None


def test_a_step_the_plan_refuses_has_a_reason_in_both_fields(tracked: Dataset) -> None:
    _ = _log(tracked, 1, digest=_digest(tracked))
    for sequence, n_rows in SIZES.items():
        add_tracks_variant(
            tracked,
            VARIANT,
            sequence,
            n_rows=n_rows,
            std_format="mosaic_v1",
            carries_tracklets=False,
        )
    plan = plan_pipeline(tracked, chain_recipe(), refuse=False)
    [problem] = plan.problems

    estimate = _estimate(tracked, plan)

    # The problem itself is in the plan's problems and the step's reason.
    reason = "the plan refuses this step, and its problems say why"
    assert problem.message
    assert estimate.memory_reason == estimate.runtime_reason == reason
    assert estimate.rows is None
    assert estimate.last_run is None


def test_a_step_that_reads_an_emptied_step_says_so(tracked: Dataset) -> None:
    plan = _planned(tracked)
    emptied = replace(plan.step("speed"), emptied=True)
    steps = tuple(emptied if step.step_id == "speed" else step for step in plan.steps)

    estimate = _estimate(tracked, replace(plan, steps=steps), "templates")

    assert estimate.rows is None
    assert estimate.memory_reason.startswith(
        "step 'speed' had every one of its entries left out"
    )


# --- times and measured memory -------------------------------------------


def test_the_time_is_the_rows_over_the_last_rate(tracked: Dataset) -> None:
    execution_id = _log(tracked, 1, digest=_digest(tracked), rows=1000, seconds=4.0)
    cost = _cost(tracked, execution_id)

    estimate = _estimate(tracked, _planned(tracked))

    rows = _rows(tracked)
    assert estimate.rows == rows
    assert estimate.apply_seconds == pytest.approx(rows / 250.0)
    assert estimate.runtime_reason == ""
    assert estimate.fit_seconds is None
    assert estimate.memory_bytes == 5_000_000
    assert estimate.memory_source == "measured"
    assert estimate.memory_bound is None
    assert estimate.memory_reason == NO_CALCULATION
    assert estimate.last_run == LastRunWire(
        run_id="run-1",
        finished_at=LONG_AGO,
        same_params=True,
        rows=1000,
        wall_seconds=cost.wall_seconds,
        peak_rss_bytes=5_000_000,
        workers=2,
        parallel_mode="thread",
        machine=f"{PROCESSOR}, 4 CPUs",
    )


def test_without_an_earlier_run_the_times_say_so(tracked: Dataset) -> None:
    estimate = _estimate(tracked, _planned(tracked))

    assert estimate.rows == _rows(tracked)
    assert estimate.runtime_reason == NO_EARLIER
    assert estimate.memory_reason == NO_CALCULATION
    assert estimate.memory_bytes is None and estimate.memory_source is None
    assert estimate.last_run is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"digest": "another"}, "the last run had other settings"),
        ({"digest": None}, "the last run's log records no settings"),
        ({"rows": 15}, "the last run computed fewer than a tenth of these rows"),
        (
            {"computed": False, "fit_seconds": 1.0},
            "the last run measured no rows",
        ),
        (
            {"batch": "an-array"},
            "the last run may be one attempt of several, such as a task of a job array",
        ),
    ],
)
def test_no_time_from_other_params_too_few_rows_or_one_task_of_an_array(
    tracked: Dataset, overrides: dict[str, object], reason: str
) -> None:
    fields: dict[str, object] = {"digest": _digest(tracked), **overrides}
    _ = _log_with(tracked, fields)

    estimate = _estimate(tracked, _planned(tracked))

    assert estimate.rows == 160
    assert estimate.apply_seconds is None
    assert estimate.runtime_reason == reason
    assert estimate.last_run is not None
    assert estimate.last_run.wall_seconds == 3.0


def _log_with(dataset: Dataset, fields: Mapping[str, object]) -> str:
    digest = fields.get("digest")
    rows = fields.get("rows", 160)
    batch = fields.get("batch", "")
    fit_seconds = fields.get("fit_seconds", 0.0)
    computed = fields.get("computed", True)
    assert digest is None or isinstance(digest, str)
    assert isinstance(rows, int) and isinstance(batch, str)
    assert isinstance(fit_seconds, float) and isinstance(computed, bool)
    return _log(
        dataset,
        1,
        digest=digest,
        rows=rows,
        batch=batch,
        fit_seconds=fit_seconds,
        computed=computed,
    )


def test_a_tenth_of_the_rows_is_enough(tracked: Dataset) -> None:
    _ = _log(tracked, 1, digest=_digest(tracked), rows=16, seconds=2.0)

    assert _estimate(tracked, _planned(tracked)).apply_seconds == pytest.approx(20.0)


@pytest.mark.parametrize(
    "fields",
    [
        {"peak": 0},
        {"batch": "an-array"},
        {"fit_seconds": 1.0},
    ],
)
def test_a_measured_peak_is_not_shown_when_it_may_be_the_fits(
    tracked: Dataset, fields: dict[str, object]
) -> None:
    peak = fields.get("peak", 5_000_000)
    batch = fields.get("batch", "")
    fit_seconds = fields.get("fit_seconds", 0.0)
    assert isinstance(peak, int) and isinstance(batch, str)
    assert isinstance(fit_seconds, float)
    _ = _log(
        tracked,
        1,
        digest=_digest(tracked),
        peak=peak,
        batch=batch,
        fit_seconds=fit_seconds,
    )

    estimate = _estimate(tracked, _planned(tracked))

    assert estimate.memory_bytes is None
    assert estimate.memory_source is None
    assert estimate.memory_reason == NO_CALCULATION


def test_params_are_pinned_before_they_are_compared(tracked: Dataset) -> None:
    recipe = _recipe(
        _step("speed", "speed-angvel"),
        _step(
            "templates",
            "extract-templates",
            inputs=[{"step": "speed"}],
            params={"n_templates": 4},
        ),
        _step(
            "kmeans",
            "global-kmeans",
            inputs=[{"step": "speed"}],
            params={"templates": {"feature": TEMPLATES_STORAGE}, "k": 2},
            after=["templates"],
        ),
    )
    _ = run_pipeline(tracked, recipe)
    _add(tracked, "seq_e", 40)
    _ = run_feature(tracked, SpeedAngvel())

    plan = plan_pipeline(tracked, recipe)
    estimate = _estimate(tracked, plan, "kmeans")

    assert plan.step("kmeans").coverage.present
    assert estimate.rows == _rows(tracked, "seq_e", inputs=SPEED_STORAGE)
    assert estimate.last_run is not None
    assert estimate.last_run.same_params
    assert estimate.apply_seconds is not None
    # No fit is due and the last run fitted, so its peak may be the fit's.
    assert estimate.fit_seconds is None
    assert estimate.memory_bytes is None
    # A fit from templates read other rows than its stream.
    assert estimate.last_run.rows is None


def test_a_reference_that_work_above_has_still_to_write_is_not_the_same_params(
    tracked: Dataset,
) -> None:
    recipe = _recipe(
        _step("speed", "speed-angvel"),
        _step(
            "templates",
            "extract-templates",
            inputs=[{"step": "speed"}],
            params={"n_templates": 4},
        ),
        _step(
            "kmeans",
            "global-kmeans",
            inputs=[{"step": "speed"}],
            params={"templates": {"step": "templates"}, "k": 2},
        ),
    )
    _ = run_pipeline(tracked, recipe)
    _add(tracked, "seq_e")
    plan = plan_pipeline(tracked, recipe)

    written = _estimate(tracked, plan, "kmeans").last_run
    assert written is not None and not written.same_params

    # As the plan has it while the step above has no run id.
    kmeans = plan.step("kmeans")
    params: dict[str, JsonValue] = dict(kmeans.spec.params)
    params["templates"] = {"feature": TEMPLATES_STORAGE, "run_id": None}
    unresolved = {
        "templates": replace(plan.step("templates"), run_id=None),
        "kmeans": replace(kmeans, spec=replace(kmeans.spec, params=params)),
    }
    steps = tuple(unresolved.get(step.step_id, step) for step in plan.steps)

    estimate = _estimate(tracked, replace(plan, steps=steps), "kmeans")

    assert estimate.last_run is not None
    assert not estimate.last_run.same_params
    # The step's params are not known, so nothing says how the last run's differ.
    assert estimate.runtime_reason == (
        "it reads step 'speed', which still has work to do"
    )


def test_a_run_over_its_whole_scope_is_found_by_its_record(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without stated states a run collects them over its scope and fits nothing.
    recipe = _recipe(
        _step("speed", "speed-angvel"),
        _step(
            "arhmm",
            "arhmm",
            inputs=[{"step": "speed"}],
            params={"n_states": 2, "n_iter": 2},
        ),
        _step(
            "statistics",
            "label-statistics",
            inputs=[{"step": "arhmm"}],
            params={"labels": {"column": "syllable"}, "fps": 30.0},
        ),
    )
    outcomes = run_pipeline(tracked, recipe).outcomes
    computed = _cost(tracked, outcomes[-1].execution_id)
    _add(tracked, "seq_e")
    # No first line is read, so only the record in the run leads to its log.
    monkeypatch.setattr(last_run, "FIRST_LINE_LOGS", 0)

    plan = plan_pipeline(tracked, recipe)
    estimate = _estimate(tracked, plan, "statistics")

    step = plan.step("statistics")
    assert step.scope_dependent and not step.fits
    assert estimate.last_run is not None
    assert estimate.last_run.run_id == computed.run_id


def test_a_fit_time_of_zero_is_not_known(tracked: Dataset) -> None:
    outcomes = run_pipeline(tracked, chain_recipe()).outcomes
    log = run_log_path(tracked.base_dir, outcomes[-1].execution_id)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    for line in lines:
        if line["ev"] == "resources":
            line["fit_seconds"] = 0.0
    _ = log.write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    _add(tracked, "seq_e")
    _ = run_feature(tracked, SpeedAngvel())

    estimate = _estimate(tracked, _planned(tracked), "templates")

    assert estimate.last_run is not None
    assert estimate.fit_seconds is None
    assert "the last run's log records no fit time" in estimate.runtime_reason


def test_the_last_fit_is_shown_with_both_row_counts(tracked: Dataset) -> None:
    recipe = _recipe(
        _step("speed", "speed-angvel"),
        _step(
            "arhmm",
            "arhmm",
            inputs=[{"step": "speed"}],
            params={"n_states": 2, "n_iter": 2},
        ),
    )
    outcomes = run_pipeline(tracked, recipe).outcomes
    fitted = _cost(tracked, outcomes[-1].execution_id)
    assert fitted.fit_seconds > 0
    _add(tracked, "seq_e", 40)
    _ = run_feature(tracked, SpeedAngvel())

    plan = plan_pipeline(tracked, recipe)
    estimate = _estimate(tracked, plan, "arhmm")

    assert plan.step("arhmm").coverage.present == frozenset()
    assert estimate.rows == _rows(tracked, *SIZES, "seq_e", inputs=SPEED_STORAGE)
    assert estimate.fit_seconds == fitted.fit_seconds
    assert estimate.last_run is not None
    assert estimate.last_run.rows == fitted.fit_input_rows
    assert estimate.last_run.rows != estimate.rows
    assert estimate.last_run.same_params
    assert estimate.memory_bytes == fitted.peak_rss_bytes

    log = run_log_path(tracked.base_dir, fitted.execution_id)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    for line in lines:
        if line["ev"] == "started":
            line["rows_batch"] = "an-array"
    _ = log.write_text("".join(f"{json.dumps(line)}\n" for line in lines))

    estimate = _estimate(tracked, plan, "arhmm")

    assert estimate.fit_seconds == fitted.fit_seconds
    assert estimate.apply_seconds is None
    assert estimate.memory_bytes is None


@pytest.mark.parametrize(
    ("machine", "text"),
    [
        (("A CPU", 16, 32), "A CPU, 16 CPUs"),
        (("A CPU", 0, 32), "A CPU, 32 CPUs"),
        (("A CPU", 0, 0), "A CPU"),
        (("", 8, 0), "8 CPUs"),
        (("A CPU", 0, 1), "A CPU, 1 CPU"),
        (("", 1, 0), "1 CPU"),
        (("", 0, 0), ""),
        (None, ""),
    ],
)
def test_the_machine_leaves_out_what_is_unknown(
    machine: tuple[str, int, int] | None, text: str
) -> None:
    facts = (
        None
        if machine is None
        else MachineFacts(
            cpu_model=machine[0],
            usable_cpus=machine[1],
            logical_cpus=machine[2],
            threads_per_core=None,
            memory_bytes=0,
            machine_class="",
        )
    )

    assert machine_text(facts) == text


# --- broken inputs and limits --------------------------------------------


def test_a_broken_input_file_and_a_missing_reference_give_reasons(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _planned(tracked)
    table = tracked.resolve_path(str(read_tracks_index(tracked)["abs_path"].iloc[2]))
    _ = table.write_bytes(b"not a parquet file")

    estimate = _estimate(tracked, plan)

    assert estimate.rows is None
    assert str(table) in estimate.memory_reason
    assert estimate.apply_seconds is None

    def missing(*_arguments: object, **_keywords: object) -> None:
        raise DefinitionReferenceMissing(
            "name", "field", "storage", None, "unpinned", "names no run"
        )

    monkeypatch.setattr(estimates_module, "resolve_references", missing)

    estimate = _estimate(tracked, plan)

    assert estimate.memory_reason == "its inputs cannot be resolved: names no run"
    assert estimate.rows is None


def test_an_input_run_removed_after_the_plan_gives_a_reason(tracked: Dataset) -> None:
    older = run_speed(tracked, 3)
    bound = {"speed": BoundRef(feature=SPEED_STORAGE, run_id=older)}
    plan = plan_pipeline(tracked, chain_recipe(), bind=bound)
    shutil.rmtree(tracked.get_root("features") / SPEED_STORAGE / older)

    estimate = _estimate(tracked, plan, "templates")

    assert estimate.rows is None
    assert not estimate.memory_reason.endswith("has no formula")


def test_a_columns_cell_that_does_not_parse_and_an_unreadable_index_give_reasons(
    tracked: Dataset,
) -> None:
    mark_as_source(tracked, [("", "seq_b")])
    plan = _planned(tracked)
    index = tracks_index_path(tracked)
    rows = read_tracks_index(tracked)
    rows.loc[rows["sequence"] == "seq_b", "table_columns"] = ""
    rows.to_csv(index, index=False)

    assert _estimate(tracked, plan).rows == _rows(tracked)

    rows.loc[rows["sequence"] == "seq_b", "table_columns"] = "not json"
    rows.to_csv(index, index=False)

    estimate = _estimate(tracked, plan)

    assert estimate.rows is None
    assert "table_columns" in estimate.memory_reason

    _ = index.write_bytes(b"\xff\xfe not an index")

    estimate = _estimate(tracked, plan)

    assert estimate.rows is None
    assert not estimate.memory_reason.endswith("has no formula")


@pytest.mark.parametrize("gone", [slice(2, 3), slice(None)], ids=["one", "all"])
def test_a_table_deleted_after_the_plan_gives_a_reason(
    tracked: Dataset, gone: slice
) -> None:
    plan = _planned(tracked)
    cells = read_tracks_index(tracked)["abs_path"].tolist()[gone]
    deleted = [tracked.resolve_path(str(cell)) for cell in cells]
    for table in deleted:
        table.unlink()

    estimate = _estimate(tracked, plan)

    assert estimate.rows is None
    assert estimate.memory_reason in {f"{table} is missing" for table in deleted}
    assert estimate.apply_seconds is None


def test_an_output_deleted_after_the_plan_gives_a_reason(tracked: Dataset) -> None:
    _ = run_feature(tracked, build_step_feature(_planned(tracked).step("speed").spec))
    plan = _planned(tracked)
    (table,) = tracked.get_root("features").rglob("seq_b*.parquet")
    table.unlink()

    estimate = _estimate(tracked, plan, "templates")

    assert (estimate.rows, estimate.memory_reason) == (None, f"{table} is missing")


def test_a_deleted_table_outside_the_step_is_no_reason(tracked: Dataset) -> None:
    scope = {"speed": Scope(entries=[("", "seq_a")])}
    recipe = _recipe(_step("speed", "speed-angvel"))
    plan = plan_pipeline(tracked, recipe, step_scopes=scope)
    cell = read_tracks_index(tracked).set_index("sequence").at["seq_c", "abs_path"]
    tracked.resolve_path(str(cell)).unlink()

    assert _estimate(tracked, plan).rows == _rows(tracked, "seq_a")


def test_a_bound_run_of_some_entries_has_the_rows_of_those(tracked: Dataset) -> None:
    some: list[Entry] = [("", "seq_a"), ("", "seq_b")]
    part = run_feature(tracked, SpeedAngvel(), scope=Scope(entries=some))
    assert part.run_id
    bound = {"speed": BoundRef(feature=SPEED_STORAGE, run_id=part.run_id)}
    plan = plan_pipeline(tracked, chain_recipe(), bind=bound, refuse=False)

    estimate = _estimate(tracked, plan, "templates")

    # The attempt computes the entries the run holds, and no others.
    assert estimate.rows == _rows(tracked, "seq_a", "seq_b", inputs=SPEED_STORAGE)


@pytest.mark.parametrize(
    ("name", "source"),
    [
        (MINIMAL_NAME, MINIMAL_SOURCE),
        (GLOBAL_NAME, GLOBAL_SOURCE),
    ],
    ids=["non-fitting", "fitting"],
)
def test_a_run_of_other_files_of_a_definition_is_not_the_last_run(
    tmp_path: Path, name: str, source: str
) -> None:
    dataset = defined_dataset(tmp_path, {name: source})
    recipe = _recipe(_step("measured", f"def:{name}"))
    _ = run_pipeline(dataset, recipe)
    add_track_sequences(dataset, ("g", "s3"))

    estimate = _estimate(dataset, _planned(dataset, recipe), "measured")

    assert estimate.last_run is not None
    assert estimate.last_run.same_params

    # Other files under the same name and the same ``version``.
    _ = define_feature(dataset, name, source + "\n# edited\n")

    estimate = _estimate(dataset, _planned(dataset, recipe), "measured")

    assert (estimate.last_run, estimate.runtime_reason) == (None, NO_EARLIER)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("build_step_feature", "its feature cannot be built"),
        ("resolve_references", "its inputs cannot be resolved"),
        ("step_entry_files", "its input files cannot be listed"),
    ],
)
def test_a_failure_says_what_could_not_be_done(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch, name: str, reason: str
) -> None:
    plan = _planned(tracked)

    def failing(*_arguments: object, **_keywords: object) -> None:
        raise KeyError("run_id")

    monkeypatch.setattr(estimates_module, name, failing)

    estimate = _estimate(tracked, plan)

    assert estimate.memory_reason == f"{reason}: KeyError: 'run_id'"


def _three_reads() -> tuple[Recipe, dict[str, Scope]]:
    """Two steps over two entries each of the tracks, and one over a third."""
    recipe = _recipe(
        _step("first", "speed-angvel"),
        _step("second", "speed-angvel", params={"step_size": 2}),
        _step("third", "speed-angvel", params={"step_size": 3}),
    )
    scopes = {
        "first": Scope(entries=[("", "seq_a"), ("", "seq_b")]),
        "second": Scope(entries=[("", "seq_c"), ("", "seq_d")]),
        "third": Scope(entries=[("", "seq_a")]),
    }
    return recipe, scopes


def test_a_step_past_the_file_limit_gives_a_reason_and_a_smaller_one_is_counted(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 3)
    recipe, scopes = _three_reads()
    plan = plan_pipeline(tracked, recipe, step_scopes=scopes)

    steps = plan_estimates(tracked, plan).steps

    assert steps["first"].rows == _rows(tracked, "seq_a", "seq_b")
    assert steps["second"].rows is None
    assert steps["second"].memory_reason == (
        "it would take the estimate past its limit of 3 input files"
    )
    assert steps["third"].rows == _rows(tracked, "seq_a")


def test_two_steps_over_the_same_files_open_each_once(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _planned(tracked, chain_with_sibling_recipe())
    opened = _count_opens(monkeypatch)

    steps = plan_estimates(tracked, plan).steps

    tracks = tracked.get_root("tracks")
    counts = Counter(path for path in opened if path.is_relative_to(tracks))
    assert steps["speed"].rows == steps["sibling"].rows == _rows(tracked)
    assert len(counts) == len(SIZES)
    assert set(counts.values()) == {1}


def _count_opens(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The files whose footers are parsed from now on."""
    opened: list[Path] = []
    parse: Callable[[Path], parquet_reader.ParquetFooter] = parquet_reader.parse_footer

    def counted(path: Path) -> parquet_reader.ParquetFooter:
        opened.append(path)
        return parse(path)

    monkeypatch.setattr(parquet_reader, "parse_footer", counted)
    return opened


def test_an_earlier_step_left_out_has_its_files_counted_and_not_opened(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, scopes = _three_reads()
    plan = plan_pipeline(tracked, recipe, step_scopes=scopes)
    opened = _count_opens(monkeypatch)

    steps = plan_estimates(tracked, plan, steps=["second"]).steps

    assert steps["second"].rows == _rows(tracked, "seq_c", "seq_d")
    assert {path.name for path in opened if "tracks" in path.parts} == {
        "seq_c.parquet",
        "seq_d.parquet",
    }

    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 3)
    steps = plan_estimates(tracked, plan, steps=["second"]).steps

    assert steps["second"].rows is None


def test_no_manifest_is_built_after_the_last_requested_step(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe, scopes = _three_reads()
    plan = plan_pipeline(tracked, recipe, step_scopes=scopes)
    built: list[int] = []
    build = input_size_module.build_manifest

    def counted(*_arguments: object, **_keywords: object) -> None:
        built.append(1)

    monkeypatch.setattr(input_size_module, "build_manifest", observed(build, counted))

    _ = plan_estimates(tracked, plan, steps=["second"])

    assert len(built) == 2


def test_each_step_asked_alone_has_the_estimate_of_the_whole_call(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _log(tracked, 1, digest="another")
    _ = _log(tracked, 2, digest="another")
    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 3)
    monkeypatch.setattr(last_run, "LOGS_READ_PER_STORAGE", 1)
    recipe, scopes = _three_reads()
    plan = plan_pipeline(tracked, recipe, step_scopes=scopes)

    whole = plan_estimates(tracked, plan).steps

    assert whole["second"].rows is None
    assert whole["third"].rows is not None
    for step_id, estimate in whole.items():
        alone = plan_estimates(tracked, plan, steps=[step_id]).steps
        assert alone == {step_id: estimate}


UNASKED_PLAN: Final[JsonValue] = {
    "recipe_digest": "108fa2394ec2e2b3",
    "fingerprint": "23d223b823af1378.WyJzcGVlZCJd",
    "scope_size": 4,
    "complete": False,
    "steps": [
        {
            "step": "speed",
            "type": "feature",
            "runs": "speed-angvel",
            "run_id": "0.3-4ee2c7a485",
            "status": "complete",
            "finished": True,
            "coverage": {
                "covers_all": False,
                "covered": 4,
                "target": 4,
                "missing_sample": [],
                "has_more": False,
            },
            "asked": 4,
            "drift": 0,
            "lane": "feature-compute",
            "parents": [],
            "storage_name": "speed-angvel__from__tracks",
            "tracks_variant": "",
            "model_run_id": "",
            "reason": None,
            "labels_variant": "",
            "step_scope": None,
            "superseded": [],
            "superseded_omitted": 0,
            "parallelizable": True,
            "workers": 1,
            "pairs": None,
            "unread": False,
            "refit": None,
            "unreachable": 0,
            "tracks_reads": 0,
            "converted_bytes": 0,
        },
        {
            "step": "sibling",
            "type": "feature",
            "runs": "speed-angvel",
            "run_id": "0.3-0708ba675d",
            "status": "partial",
            "finished": True,
            "coverage": {
                "covers_all": False,
                "covered": 2,
                "target": 4,
                "missing_sample": [["", "seq_c"], ["", "seq_d"]],
                "has_more": False,
            },
            "asked": 2,
            "drift": 0,
            "lane": "feature-compute",
            "parents": [],
            "storage_name": "speed-angvel__from__tracks",
            "tracks_variant": "",
            "model_run_id": "",
            "reason": {
                "kind": "coverage_short",
                "covered": 2,
                "target": 4,
                "missing_sample": [["", "seq_c"], ["", "seq_d"]],
            },
            "labels_variant": "",
            "step_scope": None,
            "superseded": [],
            "superseded_omitted": 0,
            "parallelizable": True,
            "workers": 1,
            "pairs": None,
            "unread": False,
            "refit": None,
            "unreachable": 0,
            "tracks_reads": 0,
            "converted_bytes": 0,
        },
        {
            "step": "templates",
            "type": "feature",
            "runs": "extract-templates",
            "run_id": "0.5-53c5381818",
            "status": "absent",
            "finished": False,
            "coverage": {
                "covers_all": False,
                "covered": 0,
                "target": 4,
                "missing_sample": [
                    ["", "seq_a"],
                    ["", "seq_b"],
                    ["", "seq_c"],
                    ["", "seq_d"],
                ],
                "has_more": False,
            },
            "asked": 4,
            "drift": 0,
            "lane": "feature-compute",
            "parents": ["speed"],
            "storage_name": "extract-templates__from__speed-angvel__from__tracks",
            "tracks_variant": "",
            "model_run_id": "",
            "reason": None,
            "labels_variant": "",
            "step_scope": None,
            "superseded": [],
            "superseded_omitted": 0,
            "parallelizable": False,
            "workers": 1,
            "pairs": None,
            "unread": False,
            "refit": None,
            "unreachable": 0,
            "tracks_reads": 0,
            "converted_bytes": 0,
        },
    ],
    "problems": [],
    "cautions": [
        {
            "step": "",
            "where": "scope",
            "message": "the plan covers all 4 entries of the dataset",
        },
        {
            "step": "",
            "where": "scope",
            "message": "step 'sibling' reads run 0.3-0708ba675d, which was asked "
            "for 2 entries. The plan covers 4. The other 2 join it. Pass "
            "a saved selection as the scope to keep the earlier set",
        },
        {
            "step": "speed",
            "where": "inputs",
            "message": "'angvel' will be missing from its output, because its input "
            "has no 'ANGLE'. If you need it, add a derive-columns step "
            "above this one that writes 'ANGLE'",
        },
        {
            "step": "sibling",
            "where": "inputs",
            "message": "'angvel' and 'angvel_step' will be missing from its output, "
            "because its input has no 'ANGLE'. If you need them, add a "
            "derive-columns step above this one that writes 'ANGLE'",
        },
    ],
    "open_requests": [],
    "cleanup": None,
    "retirable": [],
    "retirable_omitted": 0,
    "parallel": None,
    "locked_steps": [],
}


# --- the rows a run read and how it merged them --------------------------


def _speed_recipe(run: Mapping[str, JsonValue]) -> Recipe:
    step = _step("speed", "speed-angvel")
    step["run"] = dict(run)
    return _recipe(step)


@pytest.mark.parametrize(
    ("ran", "planned"),
    [
        ({"filter_start_frame": 0, "filter_end_frame": 5}, {}),
        ({}, {"filter_start_frame": 0, "filter_end_frame": 5}),
        ({"filter_end_time": 1}, {}),
    ],
    ids=["a-trial-then-all", "all-then-a-part", "a-time-window"],
)
def test_a_run_over_a_part_of_a_recording_is_not_the_last_run(
    tracked: Dataset,
    ran: dict[str, JsonValue],
    planned: dict[str, JsonValue],
) -> None:
    _ = run_pipeline(tracked, _speed_recipe(ran))
    # A dataset with more to compute, whether or not the runs share a run id.
    _add(tracked, "seq_e")

    estimate = _estimate(tracked, _planned(tracked, _speed_recipe(planned)))

    assert estimate.last_run is None
    assert estimate.apply_seconds is None
    assert estimate.memory_bytes is None
    assert estimate.runtime_reason == OTHER_ROWS


@pytest.mark.parametrize(
    "run",
    [{"filter_start_frame": 0, "filter_end_frame": 5}, {"filter_end_time": 1}],
    ids=["frames", "times"],
)
def test_a_run_over_the_same_part_of_a_recording_is_the_last_run(
    tracked: Dataset, run: dict[str, JsonValue]
) -> None:
    _ = run_pipeline(tracked, _speed_recipe(run))
    _add(tracked, "seq_e")

    estimate = _estimate(tracked, _planned(tracked, _speed_recipe(run)))

    assert estimate.last_run is not None
    assert estimate.last_run.same_params
    assert estimate.apply_seconds is not None


@pytest.mark.parametrize(
    ("recorded", "planned"),
    [({"_overlap_frames": 3}, {}), ({}, {"overlap_frames": 3})],
    ids=["ran-with-overlap", "planned-with-overlap"],
)
def test_a_run_with_another_overlap_is_not_the_last_run(
    tracked: Dataset,
    recorded: dict[str, object],
    planned: dict[str, JsonValue],
) -> None:
    _ = write_measured_run(
        tracked,
        1,
        storage=SPEED_STORAGE,
        version="0.3",
        digest=_digest(tracked),
        recorded=recorded,
    )

    estimate = _estimate(tracked, _planned(tracked, _speed_recipe(planned)))

    assert (estimate.last_run, estimate.runtime_reason) == (None, OTHER_ROWS)


@pytest.mark.parametrize(
    ("recorded", "planned", "counts"),
    [
        ({"_join": {"missing": "keep", "extra": "drop"}}, {}, False),
        ({}, {"join": {"extra": "drop"}}, False),
        ({"_join": {"missing": "keep", "extra": "refuse"}}, {"join": {}}, True),
    ],
    ids=["ran-with-a-join", "planned-with-a-join", "the-same-join"],
)
def test_a_run_counts_by_the_join_it_recorded(
    tracked: Dataset,
    recorded: dict[str, object],
    planned: dict[str, JsonValue],
    counts: bool,
) -> None:
    heading = _step(
        "heading",
        "heading",
        params={"method": "two_point", "front_idx": 0, "rear_idx": 3},
    )
    pairs = _step("pairs", "pair-position", inputs=["tracks", {"step": "heading"}])
    pairs["run"] = dict(planned)
    recipe = _recipe(heading, pairs)
    spec = _planned(tracked, recipe).step("pairs").spec
    _ = write_measured_run(
        tracked,
        1,
        storage="pair-position__from__tracks+heading__from__tracks",
        version=build_step_feature(spec).version,
        digest=step_params_digest(tracked, recipe, "pairs"),
        recorded=recorded,
    )

    estimate = _estimate(tracked, _planned(tracked, recipe), "pairs")

    assert (estimate.last_run is not None) is counts
    assert estimate.runtime_reason.endswith(OTHER_ROWS) is not counts
