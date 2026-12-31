"""The calculated memory of an estimated plan, a due fit and the warning.

Each comparison plans a step, records what its run-time check receives when the
plan is run, and compares that with the estimate made before the run. A fit is
due when the run would fit, which the run itself decides here.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

from mosaic.behavior.feature_library import (
    sequence_series,
    temporal_stacking,
    xgboost_feature,
)
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.byte_sizes import format_size
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    build_step_feature,
    plan_estimates,
    plan_pipeline,
    plan_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph import estimates as estimates_module
from mosaic.core.pipeline.graph.wire import Problem, StepEstimateWire
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.scope import Scope
from mosaic.run_cost import read_run_cost
from mosaic.runlog import run_log_dir
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    MULTI_HEAD_NAMES,
    SPEED_OF_CONVERTED_STEP,
    Interval,
    add_multi_label_labels,
    add_tracks_variant,
    calms21_dataset,
    copy_of,
    make_dataset,
)

type Check = tuple[int, str, str]
type Step = dict[str, JsonValue]

_FRAMES: Final = {"s1": 160, "s2": 240, "s3": 200, "s4": 180}
_FIRST_TWO: Final = Scope(entries=[("train", "s1"), ("train", "s2")])
_LAST_TWO: Final = Scope(entries=[("train", "s3"), ("train", "s4")])

_HEADING: Final[Step] = {
    "id": "heading",
    "type": "feature",
    "feature": "heading",
    "inputs": ["tracks"],
    "tracks": {"step": "tracks"},
    "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
}
_PAIRS: Final[Step] = {
    "id": "pairs",
    "type": "feature",
    "feature": "pair-position",
    "inputs": ["tracks", {"step": "heading"}],
    "tracks": {"step": "tracks"},
}


def _labeled(labels: Step) -> Step:
    return {
        "id": "labeled",
        "type": "feature",
        "feature": "extract-labeled-templates",
        "inputs": [{"step": "pairs"}],
        "params": {"labels": labels, "n_total": 300, "test_fraction": 0.25},
    }


_UPSTREAM: Final[tuple[Step, ...]] = (
    CONVERT_TRACKS_STEP,
    CONVERT_LABELS_STEP,
    SPEED_OF_CONVERTED_STEP,
    _HEADING,
    _PAIRS,
    _labeled({"step": "labels"}),
)

_NETWORK: Final[dict[str, JsonValue]] = {
    "device": "cpu",
    "head": "tcn",
    "head_config": {"hidden": 8, "blocks": 2},
    "batch_size": 4,
    "crop_length": 40,
    "min_run": 8,
    "learning_rate": 0.01,
    "steps": 20,
}


def _feature(
    step_id: str,
    feature: str,
    inputs: list[JsonValue],
    params: Mapping[str, JsonValue] | None = None,
    run: Mapping[str, JsonValue] | None = None,
) -> Step:
    step: Step = {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": inputs,
        "params": dict(params or {}),
    }
    if run is not None:
        step["run"] = dict(run)
    return step


_STACK: Final = _feature("stack", "temporal-stack", [{"step": "speed"}])
_XGBOOST: Final = _feature(
    "model",
    "xgboost",
    [{"step": "pairs"}],
    {
        "templates": {"step": "labeled"},
        "default_class": 0,
        "n_estimators": 3,
        "max_depth": 2,
        "n_jobs": 1,
    },
)
_SEQUENCE: Final = _feature(
    "model",
    "sequence-classifier",
    [{"step": "pairs"}],
    {
        **_NETWORK,
        "templates": {"step": "labeled"},
        "labels": {"step": "labels"},
        "default_class": 0,
    },
)
_MULTI_HEAD: Final = _feature(
    "model",
    "multi-head-classifier",
    [{"step": "pairs"}],
    {
        **_NETWORK,
        "templates": {"step": "labeled"},
        "labels": {"kind": "behavior"},
    },
)


def _recipe(*steps: Mapping[str, JsonValue]) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "memory", "steps": [dict(s) for s in steps]}
    )


def _dataset(base: Path) -> Dataset:
    return calms21_dataset(base, {"train": {"a": dict(_FRAMES)}}, seed=3, n_classes=3)


@pytest.fixture
def upstream(tmp_path: Path) -> Dataset:
    """A dataset whose labeled templates and everything above them have run."""
    ds = _dataset(tmp_path / "ds")
    _ = run_pipeline(ds, _recipe(*_UPSTREAM))
    return ds


@pytest.fixture
def heads(tmp_path: Path) -> Dataset:
    """A dataset of multi-label behaviors whose templates run has test entries."""
    groups = {"alpha-train": ("a1", "a2"), "beta-train": ("b1", "b2")}
    ds = calms21_dataset(
        tmp_path / "heads",
        {g: {"a": {name: 80 for name in names}} for g, names in groups.items()},
        seed=11,
    )
    entries = [(g, name) for g, names in groups.items() for name in names]
    for shift, (group, sequence) in enumerate(entries):
        bouts: list[Interval] = [
            (0, 1, 1, 10 + shift, 30 + shift),
            (1, 0, 1, 40, 55 + shift),
            (0, -1, 2, 20, 45 + shift),
            (1, -1, 2, 5, 25),
        ]
        scored: list[Interval] = [
            (0, 1, 1, 0, 80),
            (1, 0, 1, 0, 80),
            (0, -1, 2, 0, 80),
            (1, -1, 2, 0, 80),
        ]
        _ = add_multi_label_labels(
            ds, group, sequence, bouts, scored, names=MULTI_HEAD_NAMES
        )
    _ = run_pipeline(
        ds,
        _recipe(
            CONVERT_TRACKS_STEP,
            _HEADING,
            _PAIRS,
            _labeled({"kind": "behavior", "behavior": "attack"}),
        ),
    )
    return ds


def _full(extra: Step) -> Recipe:
    return _recipe(*_UPSTREAM, extra)


def _record_checks(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[Check]:
    """Record the bytes, description and advice of each headroom check in *module*."""
    seen: list[Check] = []

    def record(estimate: int, name: str, what: str, remedy: str) -> None:
        seen.append((estimate, what, remedy))

    monkeypatch.setattr(module, "check_memory_headroom", record)
    return seen


def _free(monkeypatch: pytest.MonkeyPatch, available: int) -> None:
    """Report *available* bytes of free memory to the estimate."""
    monkeypatch.setattr(estimates_module, "usable_memory_bytes", lambda: (0, available))


def _estimate(ds: Dataset, plan: Plan, step_id: str = "model") -> StepEstimateWire:
    return plan_estimates(ds, plan).steps[step_id]


def _memory_cautions(ds: Dataset, plan: Plan) -> tuple[Problem, ...]:
    return plan_estimates(ds, plan).cautions


def _assert_no_fit_figure(
    ds: Dataset, plan: Plan, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step ``model`` has no fit time, calculated memory or caution."""
    _free(monkeypatch, 1)

    estimates = plan_estimates(ds, plan)

    estimate = estimates.steps["model"]
    assert estimate.fit_seconds is None
    assert estimate.memory_source != "calculated"
    assert estimate.memory_reason == (
        "no fit is due, so there is no fit memory to count"
    )
    assert estimates.cautions == ()


# --- the estimate and the check ------------------------------------------


@dataclass(frozen=True)
class _Case:
    step: Step
    module: ModuleType
    bound: str


_CASES: Final = {
    "temporal-stack": _Case(_STACK, temporal_stacking, "about"),
    "xgboost": _Case(_XGBOOST, xgboost_feature, "about"),
    "sequence-classifier": _Case(_SEQUENCE, sequence_series, "about"),
    "multi-head-classifier": _Case(_MULTI_HEAD, sequence_series, "at_least"),
}


@pytest.mark.identity
@pytest.mark.parametrize("name", list(_CASES))
def test_the_estimate_before_a_run_is_what_its_check_receives(
    name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _CASES[name]
    if name.endswith("classifier"):
        _ = pytest.importorskip("torch")
    if name == "multi-head-classifier":
        ds: Dataset = request.getfixturevalue("heads")
        recipe = _recipe(
            CONVERT_TRACKS_STEP,
            _HEADING,
            _PAIRS,
            _labeled({"kind": "behavior", "behavior": "attack"}),
            case.step,
        )
    else:
        ds = request.getfixturevalue("upstream")
        recipe = _full(case.step)
    step_id = str(case.step["id"])
    plan = plan_pipeline(ds, recipe)
    _free(monkeypatch, 1)

    estimates = plan_estimates(ds, plan)
    seen = _record_checks(monkeypatch, case.module)
    _ = run_pipeline(ds, recipe)

    estimate = estimates.steps[step_id]
    assert estimate.memory_source == "calculated"
    assert estimate.memory_bound == case.bound
    assert estimate.memory_reason == ""
    n_bytes, what, advice = max(seen)
    if case.bound == "about":
        assert estimate.memory_bytes == n_bytes
    else:
        assert estimate.memory_bytes is not None
        assert 0.8 * n_bytes < estimate.memory_bytes <= n_bytes
    [caution] = estimates.cautions
    assert (caution.step, caution.where) == (step_id, "memory")
    assert estimate.memory_bytes is not None
    amount = "at least" if case.bound == "at_least" else "about"
    assert caution.message == (
        f"{what} would take {amount} {format_size(estimate.memory_bytes)} at its "
        "peak. The run refuses more than 80% of the free memory, and this machine "
        f"has {format_size(1)} free now. Another machine may have more. {advice}"
    )


def test_a_half_finished_stack_counts_the_largest_entry_left(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_STACK)
    whole = _estimate(upstream, plan_pipeline(upstream, recipe), "stack")
    _ = run_pipeline(
        upstream, recipe, step_scopes={"stack": Scope(entries=[("train", "s2")])}
    )

    plan = plan_pipeline(upstream, recipe)
    half = _estimate(upstream, plan, "stack")
    seen = _record_checks(monkeypatch, temporal_stacking)
    _ = run_pipeline(upstream, recipe)

    assert plan.step("stack").coverage.present == {("train", "s2")}
    assert len(seen) == 3
    assert half.memory_bytes == max(seen)[0]
    assert whole.memory_bytes is not None and half.memory_bytes is not None
    assert half.memory_bytes < whole.memory_bytes


@pytest.mark.parametrize(
    ("step", "reason"),
    [
        (
            _feature(
                "stack", "temporal-stack", [{"step": "speed"}, {"step": "heading"}]
            ),
            "more than one input",
        ),
        (
            _feature(
                "stack",
                "temporal-stack",
                [{"step": "speed"}],
                run={"filter_start_frame": 10},
            ),
            "frame or time filter",
        ),
        (
            _feature(
                "stack",
                "temporal-stack",
                [{"step": "speed"}],
                run={"overlap_frames": 60},
            ),
            "neighbor rows are loaded with each entry and are not counted",
        ),
    ],
    ids=["two-inputs", "frame-filter", "overlap"],
)
def test_two_inputs_a_frame_filter_or_overlap_give_a_stack_no_figure(
    upstream: Dataset, step: Step, reason: str
) -> None:
    estimate = _estimate(upstream, plan_pipeline(upstream, _full(step)), "stack")

    assert estimate.memory_source != "calculated"
    assert reason in estimate.memory_reason


def test_a_classifier_is_blank_before_its_templates_and_filled_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path / "ds")
    recipe = _full(_XGBOOST)
    _free(monkeypatch, 1)

    before = plan_estimates(ds, plan_pipeline(ds, recipe))
    _ = run_pipeline(ds, _recipe(*_UPSTREAM))
    after = plan_estimates(ds, plan_pipeline(ds, recipe))

    blank = before.steps["model"]
    assert blank.memory_bytes is None
    assert blank.memory_reason.endswith("which still has work to do")
    assert before.cautions == ()
    # The step that draws templates runs the check and has no figure.
    assert after.steps["model"].memory_source == "calculated"
    assert [caution.step for caution in after.cautions] == ["model"]


def test_templates_say_why_they_have_no_calculated_figure(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")
    _ = run_pipeline(ds, _recipe(*_UPSTREAM[:-1]))

    estimate = _estimate(ds, plan_pipeline(ds, _recipe(*_UPSTREAM)), "labeled")

    assert estimate.memory_reason == (
        "the number of labeled rows is only in the label files"
    )


def test_a_hook_that_fails_gives_a_reason(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_: object) -> None:
        raise ZeroDivisionError("no rows to divide by")

    monkeypatch.setattr(XgboostFeature, "memory_need", failing)

    estimate = _estimate(upstream, plan_pipeline(upstream, _full(_XGBOOST)))

    assert estimate.memory_reason == (
        "its memory cannot be worked out: no rows to divide by"
    )
    assert estimate.rows is not None


# --- a due fit -----------------------------------------------------------


@pytest.mark.parametrize("given", [False, True], ids=["own-fit", "given-model"])
def test_a_fitted_classifier_with_new_entries_has_no_fit_figure_and_no_warning(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch, given: bool
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
    if given:
        fitted = plan_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
        model = fitted.step("model")
        applying = _feature(
            "model",
            "xgboost",
            [{"step": "pairs"}],
            {
                "model": {"feature": model.storage_name, "run_id": model.run_id},
                "default_class": 0,
            },
        )
        recipe = _full(applying)

    plan = plan_pipeline(upstream, recipe)

    _assert_no_fit_figure(upstream, plan, monkeypatch)


def test_a_fit_in_a_linked_dataset_is_not_due(
    upstream: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
    copy = copy_of(upstream, tmp_path / "copy")

    plan = plan_pipeline(copy, recipe)

    assert plan.step("model").coverage.present == {("train", "s1"), ("train", "s2")}
    _assert_no_fit_figure(copy, plan, monkeypatch)
    # Also where the plan asks for none of the linked run's entries.
    plan = plan_pipeline(copy, recipe, step_scopes={"model": _LAST_TWO})
    assert plan.step("model").coverage.covered == frozenset()
    _assert_no_fit_figure(copy, plan, monkeypatch)


def test_a_fit_without_a_record_asked_only_for_new_entries_is_not_due(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
    plan = plan_pipeline(upstream, recipe, step_scopes={"model": _LAST_TWO})
    model = plan.step("model")
    assert model.run_id is not None
    record = feature_run_root(upstream, model.storage_name, model.run_id)
    (record / FIT_SCOPE_NAME).unlink()

    plan = plan_pipeline(upstream, recipe, step_scopes={"model": _LAST_TWO})

    assert plan.step("model").coverage.covered == frozenset()
    _assert_no_fit_figure(upstream, plan, monkeypatch)
    seen = _record_checks(monkeypatch, xgboost_feature)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _LAST_TWO})
    assert seen == []


def test_a_due_refit_has_the_figures_of_its_fit(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_XGBOOST)
    outcomes = run_pipeline(upstream, recipe).outcomes
    cost = read_run_cost(run_log_dir(upstream.base_dir), outcomes[-1].execution_id)
    assert cost is not None and cost.fit_seconds > 0

    plan = plan_pipeline(upstream, recipe, refit=["model"])
    estimate = _estimate(upstream, plan)
    seen = _record_checks(monkeypatch, xgboost_feature)
    spec = plan.step("model").spec
    _ = run_feature(upstream, build_step_feature(spec), refit=True)

    assert estimate.fit_seconds == cost.fit_seconds
    assert estimate.memory_source == "calculated"
    assert estimate.memory_bytes == seen[0][0]


def test_the_rows_of_the_last_fit_are_null_for_a_classifier_with_templates(
    upstream: Dataset,
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe)

    estimate = _estimate(
        upstream, plan_pipeline(upstream, recipe, refit=["model"]), "model"
    )

    assert estimate.last_run is not None
    assert estimate.last_run.rows is None


@pytest.mark.parametrize(
    "content", [b"not json", b"\xff\xfe not text"], ids=["not-json", "not-utf8"]
)
def test_an_unreadable_fit_record_gives_a_reason_and_no_figure_of_a_fit(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
    plan = plan_pipeline(upstream, recipe)
    model = plan.step("model")
    assert model.run_id is not None
    root = feature_run_root(upstream, model.storage_name, model.run_id)
    _ = (root / FIT_SCOPE_NAME).write_bytes(content)
    _free(monkeypatch, 1)

    estimates = plan_estimates(upstream, plan)

    estimate = estimates.steps["model"]
    assert estimate.fit_seconds is None
    assert estimate.memory_bytes is None
    assert estimate.memory_reason.startswith("its fit record cannot be read: ")
    assert estimate.memory_reason in estimate.runtime_reason
    assert estimates.cautions == ()


def test_a_fit_whose_every_apply_failed_is_not_due(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_XGBOOST)

    def failing(*_: object) -> None:
        raise ValueError("no apply")

    with monkeypatch.context() as broken:
        broken.setattr(XgboostFeature, "apply", failing)
        with pytest.raises(AllEntriesFailed):
            _ = run_pipeline(upstream, recipe)

    plan = plan_pipeline(upstream, recipe)

    model = plan.step("model")
    assert model.run_id is not None
    root = feature_run_root(upstream, model.storage_name, model.run_id)
    assert (root / FIT_SCOPE_NAME).is_file()
    assert model.coverage.present == frozenset()
    _assert_no_fit_figure(upstream, plan, monkeypatch)
    seen = _record_checks(monkeypatch, xgboost_feature)
    _ = run_pipeline(upstream, recipe)
    assert seen == []


@pytest.mark.parametrize(
    "step", [_XGBOOST, _SEQUENCE], ids=["xgboost", "sequence-classifier"]
)
def test_a_classifier_fit_never_loads_neighbor_rows(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch, step: Step
) -> None:
    if step is _SEQUENCE:
        _ = pytest.importorskip("torch")
    seen = _record_checks(
        monkeypatch, sequence_series if step is _SEQUENCE else xgboost_feature
    )

    with pytest.raises(ValueError, match="accepts_overlap = False"):
        _ = run_pipeline(upstream, _full({**step, "run": {"overlap_frames": 10}}))

    assert seen == []


# --- the warning ---------------------------------------------------------


def test_the_warning_appears_just_above_the_share_and_not_just_below(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_pipeline(upstream, _full(_XGBOOST))
    needed = _estimate(upstream, plan).memory_bytes
    assert needed is not None
    at_the_share = int(needed / 0.8)

    _free(monkeypatch, at_the_share - 1)
    above = _memory_cautions(upstream, plan)
    _free(monkeypatch, at_the_share + 2)
    below = _memory_cautions(upstream, plan)

    assert [caution.step for caution in above] == ["model"]
    assert below == ()


def test_free_memory_is_read_once_for_every_calculated_figure(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[None] = []

    def counted() -> tuple[int, int]:
        reads.append(None)
        return 0, 1

    monkeypatch.setattr(estimates_module, "usable_memory_bytes", counted)
    recipe = _recipe(*_UPSTREAM, _STACK, _XGBOOST)

    cautions = _memory_cautions(upstream, plan_pipeline(upstream, recipe))

    assert [caution.step for caution in cautions] == ["stack", "model"]
    assert len(reads) == 1


def test_no_warning_for_a_measured_figure_or_without_a_memory_reading(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_pipeline(upstream, _full(_XGBOOST))
    _free(monkeypatch, 0)

    estimates = plan_estimates(upstream, plan)

    assert estimates.steps["model"].memory_source == "calculated"
    assert estimates.cautions == ()
    # A stack without its hook shows the measured peak of its last run.
    recipe = _full(_STACK)
    _ = run_pipeline(upstream, recipe, step_scopes={"stack": _FIRST_TWO})
    plan = plan_pipeline(upstream, recipe)
    _free(monkeypatch, 1)

    def unknown(*_: object) -> None:
        raise ValueError("unknown")

    monkeypatch.setattr(
        temporal_stacking.TemporalStackingFeature, "memory_need", unknown
    )
    measured = plan_estimates(upstream, plan)

    assert measured.steps["stack"].memory_source == "measured"
    assert measured.cautions == ()


def test_a_warned_plan_still_submits_with_the_same_fingerprint(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _full(_XGBOOST)
    plan = plan_pipeline(upstream, recipe)
    _free(monkeypatch, 1)

    warned = plan_wire(plan, estimates=plan_estimates(upstream, plan))
    submitted = submit_request(upstream, recipe, expect_plan=warned.fingerprint)

    assert any(caution.where == "memory" for caution in warned.cautions)
    assert warned.fingerprint == plan_wire(plan).fingerprint
    assert submitted.request.request_id


@pytest.mark.parametrize(
    "step", [_XGBOOST, _SEQUENCE], ids=["xgboost", "sequence-classifier"]
)
def test_a_classifier_past_the_file_limit_keeps_its_memory_figure(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch, step: Step
) -> None:
    if step is _SEQUENCE:
        _ = pytest.importorskip("torch")
    plan = plan_pipeline(upstream, _full(step))
    counted = _estimate(upstream, plan)
    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 0)

    estimate = _estimate(upstream, plan)

    assert estimate.rows is None
    assert estimate.memory_source == "calculated"
    assert estimate.memory_bytes == counted.memory_bytes


@pytest.mark.parametrize("blocked", ["file-limit", "unreadable-input"])
def test_a_fitted_classifier_without_a_last_run_says_why_it_has_no_rows(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    recipe = _full(_XGBOOST)
    _ = run_pipeline(upstream, recipe, step_scopes={"model": _FIRST_TWO})
    # Without its run-log the fit has no earlier run.
    shutil.rmtree(run_log_dir(upstream.base_dir))
    plan = plan_pipeline(upstream, recipe)
    pairs = plan.step("pairs")
    assert pairs.run_id is not None
    if blocked == "file-limit":
        monkeypatch.setattr(estimates_module, "FILE_LIMIT", 0)
        said = "it would take the estimate past its limit of 0 input files"
    else:
        root = feature_run_root(upstream, pairs.storage_name, pairs.run_id)
        table = sorted(root.glob("*.parquet"))[-1]
        _ = table.write_bytes(b"no table")
        said = f"{table} cannot be read: "

    estimate = _estimate(upstream, plan)

    assert estimate.last_run is None
    assert estimate.rows is None
    assert estimate.memory_reason == "no fit is due, so there is no fit memory to count"
    assert estimate.runtime_reason.startswith(said)
    assert estimate.runtime_reason.endswith("; no earlier run")


def test_a_stack_past_the_file_limit_says_so(
    upstream: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_pipeline(upstream, _full(_STACK))
    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 0)

    estimate = _estimate(upstream, plan, "stack")

    assert estimate.memory_reason == (
        "it would take the estimate past its limit of 0 input files"
    )


# --- a fit that runs again after its inputs changed ------------------------


def test_a_fit_that_runs_again_after_its_inputs_changed_has_its_time(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "drifted")
    variant = "convert-trex.0.2-1111111111"
    for sequence in _FRAMES:
        add_tracks_variant(ds, variant, sequence, n_rows=20, std_format="mosaic_v1")
    recipe = _recipe(
        _feature("speed", "speed-angvel", ["tracks"]),
        _feature(
            "templates",
            "extract-templates",
            [{"step": "speed"}],
            {"n_templates": 8},
        ),
    )
    first = run_pipeline(ds, recipe).outcomes[-1]
    fitted = read_run_cost(run_log_dir(ds.base_dir), first.execution_id)
    assert fitted is not None and fitted.fit_seconds > 0
    add_tracks_variant(ds, variant, "s1", n_rows=40, std_format="mosaic_v1")
    _ = run_feature(ds, SpeedAngvel())

    plan = plan_pipeline(ds, recipe)
    estimate = _estimate(ds, plan, "templates")
    again = run_pipeline(ds, recipe).outcomes[-1]

    step = plan.step("templates")
    assert step.refit is not None
    assert step.coverage.present
    assert estimate.fit_seconds == fitted.fit_seconds
    # The run fits again, under the run id it had.
    refitted = read_run_cost(run_log_dir(ds.base_dir), again.execution_id)
    assert refitted is not None and refitted.fit_seconds > 0
    assert again.run_id == first.run_id
