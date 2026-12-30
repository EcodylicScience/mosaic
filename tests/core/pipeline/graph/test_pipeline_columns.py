"""Pipeline validation reads each feature's column contract, with no dataset.

All of a step's inputs are merged into one frame, and a feature reads columns
from it by name. Each feature declares the columns it reads (``requires``) and
the columns of its output (``provides``). Validation walks the recipe and
propagates, per step, the columns guaranteed and the columns possible. A
required column absent from every input is a problem. A column that an input may
contain is a caution.

The recipe at the center is a real analysis graph of 20 steps, copied from the
guppies paper into ``tests/data``. It validates. Three copies of it, each wired
wrong in a way that once failed only at run time, do not.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.behavior.feature_library.derive_columns import DeriveColumns
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.individual_aggregate import IndividualAggregate
from mosaic.behavior.feature_library.roi_occupancy import RoiOccupancy
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.neighbor_delta_response import (
    NeighborDeltaResponse,
)
from mosaic.behavior.feature_library.sequence_aggregate import SequenceAggregate
from mosaic.behavior.feature_library.track_coverage import TrackCoverage
from mosaic.cli import app
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.column_contract import (
    META_KEPT,
    Column,
    Conditional,
    PAYLOAD_LABEL,
    NamedColumns,
    ParamColumn,
    Payload,
    Prefix,
    Provides,
    contract_fields,
    declared_requires,
    param_values,
)
from mosaic.core.pipeline.graph import (
    TRACKS_INPUT,
    UNKNOWN_COLUMNS,
    ColumnSet,
    Declaration,
    DeclarationCatalog,
    FeatureStepSpec,
    Problem,
    Recipe,
    RecipeInvalid,
    Step,
    StepRef,
    attach_candidates,
    can_connect,
    check_recipe,
    declaration_catalog,
    editor_catalog,
    input_candidates,
    insert_candidates,
    read_recipe,
    resolved_columns,
    validation_report,
)
from mosaic.core.pipeline.graph.validate import JoinInput, level_caution, pair_rules
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph.columns import (
    column_holders,
    measured_columns,
    merged_input,
    need_status,
    needs_of,
    output_columns,
    pair_rule_read,
    provided_wire,
    provider_phrase,
    providers_of,
    requires_wire,
    tracks_columns,
    tracks_provides,
)
from mosaic.core.pipeline.graph.validate import merge_cautions
from mosaic.core.pipeline.graph.wire import ColumnProvider, NeedStatus
from mosaic.core.pipeline.loading import load_entry_data
from mosaic.core.regions import CircleShape, Roi
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    defined_dataset,
    assert_writes_declared_columns,
    GUPPIES_RECIPE,
    KEYPOINT_CONVERTER_FORMATS,
    catalog_without_contract,
    golden_path,
    guppies_recipe,
    read_golden,
    stored_specs,
)

DELTA_STEPS = (
    "delta_focal_n10",
    "delta_focal_bf_n10",
    "delta_model_n10",
    "delta_focal_n30",
    "delta_focal_bf_n30",
    "delta_model_n30",
)
"""The guppies recipe's nn-delta-response steps, each reading ``ANGLE``."""

runner = CliRunner()


def _rewired(recipe: Recipe, step_id: str, inputs: list[str]) -> Recipe:
    """*recipe* with *step_id* reading *inputs*, each a step id or ``tracks``."""
    items: list[str | StepRef] = [
        TRACKS_INPUT if name == TRACKS_INPUT else StepRef(step=name) for name in inputs
    ]
    steps: list[Step] = [
        step.model_copy(update={"inputs": items}) if step.id == step_id else step
        for step in recipe.steps
    ]
    return recipe.model_copy(update={"steps": steps})


def _with_params(recipe: Recipe, step_id: str, params: dict[str, JsonValue]) -> Recipe:
    """*recipe* with *params* set on *step_id*, over the params it has."""
    steps: list[Step] = [
        step.model_copy(update={"params": {**step.params, **params}})
        if step.id == step_id
        else step
        for step in recipe.steps
    ]
    return recipe.model_copy(update={"steps": steps})


def _inputs_of(recipe: Recipe, step_id: str) -> list[str]:
    """The ids *step_id* reads, ``tracks`` included."""
    step = recipe.step(step_id)
    assert isinstance(step, FeatureStepSpec)
    return [item if isinstance(item, str) else item.step for item in step.inputs]


# --- the guppies recipe ---------------------------------------------------------


def test_the_guppies_recipe_validates_with_cautions_only() -> None:
    """Its one unconfirmed column is ``ANGLE``, possible in its tracks by schema."""
    report = validation_report(read_golden(GUPPIES_RECIPE))

    assert report.valid, report.problems
    assert report.problems == ()
    assert [caution.step for caution in report.cautions] == list(DELTA_STEPS)
    assert all("'ANGLE'" in caution.message for caution in report.cautions)
    (merged,) = merge_cautions(report.cautions)
    assert merged.step == DELTA_STEPS[0]
    assert all(f"'{step}'" in merged.message for step in DELTA_STEPS[1:])


def test_nearest_neighbor_reading_speed_is_refused_at_its_inputs() -> None:
    """The wire that used to fail at run time with "not a track-shaped table"."""
    recipe = _rewired(guppies_recipe(), "nn", ["speed"])
    expected = (
        "nearest-neighbor reads a track-shaped table, and speed-angvel neither "
        "passes its input through nor writes X and Y"
    )

    assert check_recipe(recipe) == (Problem("nn", "inputs", expected),)


def test_a_delta_step_without_its_neighbor_input_is_refused() -> None:
    """The wire that used to fail with "needs a neighbor id column"."""
    guppies = guppies_recipe()
    without_nn = [
        name for name in _inputs_of(guppies, "delta_focal_n10") if name != "nn"
    ]
    recipe = _rewired(guppies, "delta_focal_n10", without_nn)
    expected = (
        "needs 'nn_id' or 'nn_fishID', and its merged input from smooth, speed, "
        "focal_tags lacks it. nearest-neighbor provides it"
    )

    assert check_recipe(recipe) == (Problem("delta_focal_n10", "inputs", expected),)


def test_a_bins_step_reading_speed_names_every_response_column() -> None:
    """The wire that used to raise a ``KeyError`` inside ``nn-delta-bins``."""
    recipe = _rewired(guppies_recipe(), "bins_focal_n10", ["speed", "focal_tags"])

    problems = check_recipe(recipe)

    assert [(problem.step, problem.where) for problem in problems] == [
        ("bins_focal_n10", "inputs")
    ] * 4
    for column, problem in zip(
        ("neighbor_x", "neighbor_y", "dangle", "dspeed"), problems, strict=True
    ):
        # neighbor-delta-response writes the delta columns while delta_response is set.
        condition = " (when delta_response is set)" if column[0] == "d" else ""
        assert problem.message == (
            f"needs '{column}', and its merged input from speed, focal_tags "
            f"lacks it. neighbor-delta-response{condition}; nn-delta-response "
            "provide it"
        )


@pytest.mark.parametrize(
    "category_specs",
    [[], [{"source_col": "speed_smooth", "new_col": "fast"}]],
    ids=["no-spec", "a-spec-writing-another-column"],
)
def test_a_bins_step_without_a_category_column_is_a_caution(
    category_specs: JsonValue,
) -> None:
    """``nn-delta-bins`` writes rows per focal or neighbor category, and none without.

    Without ``focal_tags`` no step writes ``Focal_fish``, and so ``nn-delta-response``
    writes no ``neighbor_focal``. The tracks may contain ``Focal_fish``. A spec
    writing a third column leaves both category columns to the input.
    """
    guppies = guppies_recipe()
    kept = {"smooth", "speed", "nn", "delta_focal_n10", "bins_focal_n10"}
    recipe = guppies.model_copy(
        update={"steps": [step for step in guppies.steps if step.id in kept]}
    )
    for step_id in ("delta_focal_n10", "bins_focal_n10"):
        without_tags = [
            name for name in _inputs_of(recipe, step_id) if name != "focal_tags"
        ]
        recipe = _rewired(recipe, step_id, without_tags)
    recipe = _with_params(recipe, "bins_focal_n10", {"category_specs": category_specs})

    report = validation_report(recipe.model_dump(mode="json"))

    assert report.valid, report.problems
    (caution,) = [c for c in report.cautions if c.step == "bins_focal_n10"]
    assert "'Focal_fish' or 'neighbor_focal'" in caution.message


_CATEGORY_FROM_SPEED: dict[str, JsonValue] = {
    "focal_category_col": "fast",
    "neighbor_category_col": "neighbor_fast",
    "category_specs": [
        {"source_col": "speed_smooth", "new_col": "fast", "quantile": 0.5}
    ],
}
"""Bins whose focal category column a spec writes from the smoothed speed."""


def _bins_below_delta(speed_params: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """``nn-delta-response`` over the tracks, then bins under :data:`_CATEGORY_FROM_SPEED`."""

    def feature(
        step_id: str, slug: str, inputs: list[JsonValue], params: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        return {
            "id": step_id,
            "type": "feature",
            "feature": slug,
            "inputs": inputs,
            "params": params,
        }

    return {
        "steps": [
            feature("heading", "heading", [TRACKS_INPUT], {}),
            feature("speed", "speed-angvel", [TRACKS_INPUT], speed_params),
            feature("nn", "nearest-neighbor", [TRACKS_INPUT], {}),
            feature(
                "delta",
                "nn-delta-response",
                [TRACKS_INPUT, {"step": "heading"}, {"step": "speed"}, {"step": "nn"}],
                {"speed_col": "speed"},
            ),
            feature("bins", "nn-delta-bins", [{"step": "delta"}], _CATEGORY_FROM_SPEED),
        ]
    }


def test_a_category_column_that_a_spec_writes_is_not_required_of_the_input() -> None:
    """The input lacks ``fast`` and ``neighbor_fast``, and has the spec's source."""
    report = validation_report(_bins_below_delta({"smooth_window": 5}))

    assert report.valid, report.problems
    assert [caution for caution in report.cautions if caution.step == "bins"] == []


def test_a_spec_whose_source_column_is_missing_is_a_problem() -> None:
    """``speed_smooth`` exists only when ``smooth_window`` is set."""
    report = validation_report(_bins_below_delta({}))
    expected = (
        "needs 'speed_smooth', and its merged input from delta lacks it. "
        "speed-angvel (when smooth_window is set) provides it"
    )

    assert report.problems == (Problem("bins", "inputs", expected),)


def test_the_fixture_is_the_recipe_the_paper_runs() -> None:
    """Twenty steps, joins of up to five inputs: the shape the checks are about."""
    recipe = guppies_recipe()

    assert len(recipe.steps) == 20
    assert max(len(_inputs_of(recipe, step.id)) for step in recipe.steps) == 5


# --- one wire ---------------------------------------------------------------------


def test_a_track_input_is_refused_below_a_feature_that_drops_the_track_frame() -> None:
    catalog = declaration_catalog()
    consumer = catalog.entries["nearest-neighbor"].consumes

    assert not can_connect(catalog.entries["speed-angvel"].produces, consumer)
    assert can_connect(catalog.entries["trajectory-smooth"].produces, consumer)
    assert can_connect(catalog.entries[TRACKS_INPUT].produces, consumer)


def test_attaching_nearest_neighbor_follows_the_same_rule() -> None:
    recipe = guppies_recipe()

    below_speed = attach_candidates(recipe, "speed").candidates["nearest-neighbor"]
    below_smooth = attach_candidates(recipe, "smooth").candidates["nearest-neighbor"]

    assert not below_speed.allowed
    assert "neither passes its input through" in below_speed.reason
    assert below_smooth.allowed
    assert below_smooth.template == {
        "type": "feature",
        "feature": "nearest-neighbor",
        "inputs": [{"step": "smooth"}],
    }


# --- a step still being wired -------------------------------------------------------


def _partial_delta() -> Recipe:
    """The guppies recipe's upstream, and a delta step reading only ``smooth``."""
    guppies = guppies_recipe()
    kept = [
        step
        for step in guppies.steps
        if step.id in {"smooth", "ff10", "speed", "nn", "focal_tags"}
    ]
    return Recipe.model_validate(
        {
            "steps": [
                *(step.model_dump(mode="json") for step in kept),
                {
                    "id": "delta",
                    "type": "feature",
                    "feature": "nn-delta-response",
                    "inputs": [{"step": "smooth"}],
                    "params": {"speed_col": "speed_smooth"},
                },
                {
                    "id": "bins",
                    "type": "feature",
                    "feature": "nn-delta-bins",
                    "inputs": [{"step": "delta"}],
                },
            ]
        }
    )


def test_input_candidates_offer_the_steps_that_supply_what_is_still_needed() -> None:
    answer = input_candidates(_partial_delta(), "delta")

    assert answer.step == "delta"
    still = {still.need.label: still for still in answer.still_needs}
    assert set(still) == {
        "'ANGLE'",
        "'speed_smooth' or 'speed'",
        "'nn_id' or 'nn_fishID'",
    }
    assert still["'nn_id' or 'nn_fishID'"].status == "absent"
    assert [p.feature for p in still["'nn_id' or 'nn_fishID'"].providers] == [
        "nearest-neighbor"
    ]
    assert still["'ANGLE'"].status == "possible"

    nn = answer.candidates["nn"]
    assert nn.allowed
    assert nn.input == {"step": "nn"}
    assert "nn_id" in nn.supplies
    assert nn.meets == ("'nn_id' or 'nn_fishID'",)
    speed = answer.candidates["speed"]
    assert speed.allowed
    assert "speed_smooth" in speed.supplies
    assert speed.meets == ("'speed_smooth' or 'speed'",)


def test_input_candidates_never_offer_the_step_its_inputs_or_its_descendants() -> None:
    answer = input_candidates(_partial_delta(), "delta")

    assert not {"delta", "bins", "smooth"} & set(answer.candidates)
    assert answer.candidates[TRACKS_INPUT].input == TRACKS_INPUT


def _speed(step_id: str, params: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """A ``speed-angvel`` step over ``smooth``."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": [{"step": "smooth"}],
        "params": params,
    }


def _speed_twice(
    params_a: dict[str, JsonValue], params_b: dict[str, JsonValue]
) -> tuple[Recipe, Recipe]:
    """An aggregate reading ``speed_a``, and one reading ``speed_a`` and ``speed_b``."""
    upstream: list[JsonValue] = [
        _SMOOTH,
        _speed("speed_a", params_a),
        _speed("speed_b", params_b),
    ]
    partial = read_recipe(
        {"steps": [*upstream, _aggregate("speed", [{"step": "speed_a"}])]}
    )
    joined = read_recipe(
        {
            "steps": [
                *upstream,
                _aggregate("speed", [{"step": "speed_a"}, {"step": "speed_b"}]),
            ]
        }
    )
    return partial, joined


def test_two_runs_of_one_feature_may_both_be_inputs() -> None:
    """They share a storage name, and their params give them two identifiers.

    The candidate offered for a step and the validation of the wire it makes agree.
    """
    partial, joined = _speed_twice({"smooth_window": 5}, {"step_size": 4})

    assert input_candidates(partial, "aggregate").candidates["speed_b"].allowed
    assert check_recipe(joined) == ()


@pytest.mark.parametrize(
    ("params_a", "params_b"),
    [({"step_size": 4}, {"step_size": 4}), ({}, {"step_size": None})],
    ids=["the-same-params", "a-default-written-out"],
)
def test_two_steps_that_resolve_to_one_run_are_not_two_inputs(
    params_a: dict[str, JsonValue], params_b: dict[str, JsonValue]
) -> None:
    """A plan gives them one run id, which a step's inputs list once.

    Validation reports the wire, and the candidate for it is refused with the same
    reason.
    """
    partial, joined = _speed_twice(params_a, params_b)
    expected = (
        "'speed_a' and 'speed_b' run speed-angvel with the same params, inputs "
        "and run arguments. They resolve to one run, and a step reads each run once"
    )

    assert check_recipe(joined) == (Problem("aggregate", "inputs", expected),)
    candidate = input_candidates(partial, "aggregate").candidates["speed_b"]
    assert not candidate.allowed
    assert candidate.reason == expected


def test_one_step_listed_twice_among_the_inputs_is_a_problem() -> None:
    recipe = read_recipe(
        {
            "steps": [
                _SMOOTH,
                _speed("speed_a", {}),
                _aggregate("speed", [{"step": "speed_a"}, {"step": "speed_a"}]),
            ]
        }
    )
    expected = (
        "'speed_a' appears 2 times among the inputs, and a step reads each input once"
    )

    assert check_recipe(recipe) == (Problem("aggregate", "inputs", expected),)


def test_a_still_needed_column_is_a_problem_once_the_recipe_is_finished() -> None:
    """The partial answer and validation agree on what is missing."""
    problems = check_recipe(_partial_delta())

    assert [(problem.step, problem.where) for problem in problems] == [
        ("delta", "inputs"),
        ("delta", "inputs"),
    ]
    assert "'speed_smooth' or 'speed'" in problems[0].message
    assert "'nn_id' or 'nn_fishID'" in problems[1].message


def test_input_candidates_refuse_a_step_that_reads_no_inputs() -> None:
    recipe = Recipe.model_validate(
        {"steps": [{"id": "trex", "type": "op", "kind": "trex"}]}
    )
    with pytest.raises(RecipeInvalid) as raised:
        _ = input_candidates(recipe, "trex")
    assert raised.value.problems[0].where == "kind"
    with pytest.raises(RecipeInvalid):
        _ = input_candidates(recipe, "no-such-step")


# --- providers in a track space -----------------------------------------------------

_METRICS: dict[str, JsonValue] = {
    "id": "metrics",
    "type": "feature",
    "feature": "ffgroups-metrics",
    "inputs": ["tracks"],
}
"""A planar tracks reader whose ``speed`` its tracks lack.

``speed-angvel`` (planar) and ``pair-world`` (world frame) both write ``speed``.
"""


def _speed_need() -> NamedColumns:
    """The ``speed`` requirement of ``ffgroups-metrics``."""
    declared = declaration_catalog().get("ffgroups-metrics")
    assert declared is not None and declared.requires is not None
    [speed] = [
        need
        for need in needs_of(declared.requires, declared.param_defaults)
        if need.label == "'speed'"
    ]
    return speed


def _speed_providers(consumer: Declaration, besides: str = "") -> list[str]:
    """The providers of ``speed`` offered to a step declared as *consumer*."""
    catalog = declaration_catalog()
    providers = providers_of(
        _speed_need(),
        catalog,
        tracks_columns(catalog),
        besides=besides,
        consumer=consumer,
    )
    return [provider.feature for provider in providers]


def _declared(slug: str) -> Declaration:
    declared = declaration_catalog().get(slug)
    assert declared is not None
    return declared


def test_a_planar_tracks_reader_is_offered_no_world_frame_provider() -> None:
    answer = input_candidates(read_recipe({"steps": [_METRICS]}), "metrics")

    still = {still.need.label: still for still in answer.still_needs}
    assert [provider.feature for provider in still["'speed'"].providers] == [
        "speed-angvel"
    ]


def test_a_world_frame_tracks_reader_is_offered_no_planar_provider() -> None:
    """A reader of the world space alone, with inputs of any row shape.

    As registered it requires the track shape, which neither provider's output
    keeps, so the track space would never be the reason one is left out.
    """
    reader = _declared("pair-world")
    any_shape = replace(
        reader,
        consumes=replace(reader.consumes, requires_track_shape=False),
        track_spaces=("world_m",),
    )

    assert _speed_providers(any_shape) == ["pair-world"]


def test_a_reader_of_features_alone_is_offered_providers_in_every_space() -> None:
    """It reads no tracks, so the space of its input's tracks is its input's to check."""
    providers = _speed_providers(_declared("global-kmeans"), besides="global-kmeans")

    assert {"pair-world", "speed-angvel"} <= set(providers)


def test_the_problem_for_an_absent_column_names_providers_in_the_step_space() -> None:
    report = validation_report({"steps": [_METRICS]})

    [message] = [
        problem.message
        for problem in report.problems
        if problem.step == "metrics" and "'speed'" in problem.message
    ]
    assert message.endswith("speed-angvel provides it"), message
    assert "pair-world" not in message


# --- what decides a column ---------------------------------------------------------------


def _speed_then_summary(speed_params: dict[str, object]) -> Recipe:
    return Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "params": speed_params,
                },
                {
                    "id": "summary",
                    "type": "feature",
                    "feature": "social-motion-summary",
                    "inputs": [{"step": "speed"}],
                    "params": {"speed_col": "speed_smooth"},
                },
            ]
        }
    )


def test_a_column_a_param_decides_is_guaranteed_or_absent_from_the_recipe() -> None:
    """``speed_smooth`` exists when, and only when, ``smooth_window`` is set."""
    assert check_recipe(_speed_then_summary({"smooth_window": 5})) == ()

    problems = check_recipe(_speed_then_summary({}))
    assert len(problems) == 1
    assert problems[0].message.endswith(
        "speed-angvel (when smooth_window is set) provides it"
    )


def test_a_column_an_upstream_column_decides_is_only_possible() -> None:
    """``angvel`` needs ``ANGLE``, which the tracks may contain by schema."""
    columns = resolved_columns(_speed_then_summary({"smooth_window": 5}))["speed"]

    assert {"speed", "vx", "vy", "speed_smooth", "id", "frame"} <= columns.guaranteed
    assert "angvel" in columns.possible - columns.guaranteed
    assert "speed_step" not in columns.possible


def test_a_passthrough_keeps_its_input_and_adds_its_own() -> None:
    columns = resolved_columns(guppies_recipe())["smooth"]

    assert {"X", "Y", "id", "frame", "bad_frame"} <= columns.guaranteed
    assert "ANGLE" in columns.possible
    assert "poseX" in columns.possible_prefixes


_SMOOTH_MARKS = frozenset(
    {"bad_frame", "interpolated", "interp_run_frames", "unbridgeable", "long_interp"}
)


@pytest.mark.parametrize(
    "inputs", [("smooth", "ff20", "speed"), ("nn", "speed", "ff10", "smooth")]
)
def test_the_smoothing_marks_reach_a_summary_under_their_own_names(
    inputs: tuple[str, ...],
) -> None:
    """A summary's ``exclude_cols`` names the marks, wherever ``smooth`` merges in."""
    columns = resolved_columns(guppies_recipe())

    merged = merged_input([columns[step] for step in inputs])

    assert merged.guaranteed >= _SMOOTH_MARKS


def _aggregate(column: str, inputs: list[JsonValue]) -> dict[str, JsonValue]:
    """A ``frame-aggregate`` step over *column*, reading *inputs*."""
    return {
        "id": "aggregate",
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": inputs,
        "params": {"columns": [column]},
    }


_SMOOTH: dict[str, JsonValue] = {
    "id": "smooth",
    "type": "feature",
    "feature": "trajectory-smooth",
}


@pytest.mark.parametrize("column", ["poseP0", "X#head"])
@pytest.mark.parametrize("via", [TRACKS_INPUT, "smooth"])
def test_a_tracker_column_no_declaration_names_is_a_caution(
    column: str, via: str
) -> None:
    """SLEAP writes ``poseP0`` and TRex writes ``X#head``, two columns outside every schema."""
    reads: JsonValue = via if via == TRACKS_INPUT else {"step": via}
    report = validation_report({"steps": [_SMOOTH, _aggregate(column, [reads])]})

    assert report.valid, report.problems
    (caution,) = [caution for caution in report.cautions if caution.step == "aggregate"]
    assert f"'{column}'" in caution.message


def test_the_tracks_may_hold_a_third_axis() -> None:
    """``mosaic_world_v1`` requires ``Z`` and its keypoints carry ``poseZ``."""
    possible = tracks_provides()
    columns = {
        c.column.name for c in possible.conditional if isinstance(c.column, Column)
    }
    prefixes = {
        c.column.prefix for c in possible.conditional if isinstance(c.column, Prefix)
    }

    assert "Z" in columns
    assert {"poseX", "poseY", "poseZ"} <= prefixes


def test_the_tracks_still_feed_keypoint_kinematics() -> None:
    steps: list[JsonValue] = [
        {
            "id": "kin",
            "type": "feature",
            "feature": "keypoint-kinematics",
            "inputs": [TRACKS_INPUT],
        }
    ]

    report = validation_report({"steps": steps})

    assert report.valid, report.problems


def test_a_column_a_feature_writes_is_absent_from_the_tracks() -> None:
    """The tracks contain a column that a declaration names only where a schema does."""
    report = validation_report({"steps": [_aggregate("nn_id", [TRACKS_INPUT])]})
    expected = (
        "needs 'nn_id', and its merged input from tracks lacks it. "
        "nearest-neighbor; nn-delta-response provide it"
    )

    assert report.problems == (Problem("aggregate", "inputs", expected),)


def test_a_missing_track_column_names_the_tracks_input() -> None:
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
    }
    report = validation_report({"steps": [speed, _aggregate("X", [{"step": "speed"}])]})
    expected = (
        "needs 'X', and its merged input from speed lacks it. "
        "The tracks input provides it"
    )

    assert report.problems == (Problem("aggregate", "inputs", expected),)

    delta: dict[str, JsonValue] = {
        "id": "delta",
        "type": "feature",
        "feature": "nn-delta-response",
        "inputs": [{"step": "speed"}],
    }
    answer = input_candidates(read_recipe({"steps": [speed, delta]}), "delta")
    still = {still.need.label: still for still in answer.still_needs}
    assert [provider.feature for provider in still["'X'"].providers] == [TRACKS_INPUT]
    assert "'X'" in answer.candidates[TRACKS_INPUT].meets


def test_an_undeclared_producer_never_causes_a_refusal() -> None:
    """Below an undeclared step, a requirement is a caution."""
    document: dict[str, object] = {
        "steps": [
            {"id": "subsample", "type": "feature", "feature": "track-subsample"},
            {
                "id": "bins",
                "type": "feature",
                "feature": "nn-delta-bins",
                "inputs": [{"step": "subsample"}],
            },
        ]
    }
    report = validation_report(document, catalog_without_contract("track-subsample"))

    assert report.valid, report.problems
    unchecked = [caution for caution in report.cautions if caution.step == "bins"]
    assert len(unchecked) == 1
    assert "cannot be checked" in unchecked[0].message
    assert "'neighbor_x'" in unchecked[0].message


def test_an_undeclared_consumer_is_listed_unchecked_and_not_cautioned() -> None:
    report = validation_report(
        {
            "steps": [
                {"id": "smooth", "type": "feature", "feature": "trajectory-smooth"},
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "smooth"}],
                },
            ]
        },
        catalog_without_contract("trajectory-smooth"),
    )

    assert report.valid
    assert report.unchecked == ("smooth",)
    assert all(caution.step != "smooth" for caution in report.cautions)


def test_a_document_that_does_not_parse_lists_no_unchecked_step() -> None:
    report = validation_report({"steps": [{"id": "a", "type": "feature"}]})

    assert not report.valid
    assert report.unchecked == ()


@pytest.mark.parametrize(
    ("available", "status"),
    [
        (ColumnSet(guaranteed=frozenset({"frame", "speed"})), "guaranteed"),
        (ColumnSet(guaranteed_prefixes=frozenset({"poseX"})), "guaranteed"),
        (
            ColumnSet(guaranteed=frozenset({"frame"}), possible=frozenset({"speed"})),
            "possible",
        ),
        (ColumnSet(possible_prefixes=frozenset({"poseX"})), "possible"),
        (ColumnSet(guaranteed=frozenset({"frame", "id"}), unlisted=True), "possible"),
        (UNKNOWN_COLUMNS, "unknown"),
        (ColumnSet(guaranteed=frozenset({"frame", "id", "fps", "label"})), "absent"),
    ],
)
def test_a_payload_requirement_reads_any_column_outside_the_bookkeeping(
    available: ColumnSet, status: NeedStatus
) -> None:
    assert need_status(NamedColumns(payload=True), available) == status


def _payload_catalog() -> DeclarationCatalog:
    """The registries' catalog, with two declarations a payload test needs.

    ``extract-templates`` requires a numeric payload and passes its input
    through. The output of ``heading`` lacks a payload column, because it is
    declared to write the identity columns alone.
    """
    catalog = declaration_catalog()
    entries = dict(catalog.entries)
    entries["extract-templates"] = replace(
        entries["extract-templates"],
        requires=(Payload(),),
        provides=Provides(passthrough=True),
    )
    entries["heading"] = replace(
        entries["heading"], provides=Provides(conditional=META_KEPT)
    )
    return DeclarationCatalog(entries=entries)


def _templates_over(feature: str) -> dict[str, JsonValue]:
    return {
        "steps": [
            {"id": "upstream", "type": "feature", "feature": feature},
            {
                "id": "templates",
                "type": "feature",
                "feature": "extract-templates",
                "inputs": [{"step": "upstream"}],
                "params": {"n_templates": 10},
            },
        ]
    }


def test_validation_meets_a_payload_requirement_with_any_measurement() -> None:
    report = validation_report(_templates_over("speed-angvel"), _payload_catalog())

    assert report.valid, report.problems
    assert all(caution.step != "templates" for caution in report.cautions)
    assert report.unchecked == ()


def test_validation_refuses_a_payload_requirement_on_identity_columns_alone() -> None:
    report = validation_report(_templates_over("heading"), _payload_catalog())

    problems = [problem for problem in report.problems if problem.step == "templates"]
    assert [problem.where for problem in problems] == ["inputs"]
    assert problems[0].message.startswith(f"needs {PAYLOAD_LABEL}")


def test_the_catalog_states_a_payload_requirement() -> None:
    (need,) = requires_wire((Payload(),), {})

    assert need.payload
    assert need.label == PAYLOAD_LABEL
    assert (need.columns, need.prefixes) == ((), ())


# --- columns an aggregate keeps -------------------------------------------------------

AGGREGATES = ("frame-aggregate", "sequence-aggregate", "individual-aggregate")
"""The aggregates that take ``keep_columns``."""


def _aggregate_step(
    step_id: str, feature: str, inputs: list[JsonValue], keep: list[str]
) -> dict[str, JsonValue]:
    """An aggregate of ``speed`` that keeps the columns *keep*."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": inputs,
        "params": {"columns": ["speed"], "aggs": ["mean"], "keep_columns": list(keep)},
    }


_SPEED: dict[str, JsonValue] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
}


@pytest.mark.parametrize("feature", AGGREGATES)
def test_a_kept_column_that_the_feature_input_cannot_provide_is_refused(
    feature: str,
) -> None:
    """``speed-angvel`` declares no ``strain``, and the merged input holds no tracks."""
    steps = [_SPEED, _aggregate_step("agg", feature, [{"step": "speed"}], ["strain"])]
    expected = (
        "needs 'strain', and its merged input from speed lacks it. "
        "The tracks input may contain it"
    )

    assert validation_report({"steps": steps}).problems == (
        Problem("agg", "inputs", expected),
    )


@pytest.mark.parametrize("feature", AGGREGATES)
def test_a_subgroup_list_naming_a_column_the_input_lacks_is_refused(
    feature: str,
) -> None:
    """``speed-angvel`` declares ``vx`` and no ``tag``, and a list needs both."""
    step: dict[str, JsonValue] = {
        "id": "agg",
        "type": "feature",
        "feature": feature,
        "inputs": [{"step": "speed"}],
        "params": {
            "columns": ["speed"],
            "aggs": ["mean"],
            "subgroup_col": ["vx", "tag"],
        },
    }
    expected = (
        "needs 'tag', and its merged input from speed lacks it. "
        "The tracks input may contain it"
    )

    assert validation_report({"steps": [_SPEED, step]}).problems == (
        Problem("agg", "inputs", expected),
    )


def test_a_segment_column_is_named_in_the_wire_only_while_set() -> None:
    """``speed-angvel`` needs the column ``segment_col`` names, and none when unset."""
    named = SpeedAngvel.Params(segment_col="cam_id").model_dump(mode="json")
    unset = SpeedAngvel.Params().model_dump(mode="json")

    needs = [
        need
        for need in requires_wire(SpeedAngvel.requires, named)
        if need.params == ("segment_col",)
    ]
    unset_wire = requires_wire(SpeedAngvel.requires, unset)

    assert [need.columns for need in needs] == [("cam_id",)]
    assert [need.columns for need in unset_wire] == [
        ("id",),
        ("X",),
        ("Y",),
        ("time",),
    ]
    assert not [need for need in unset_wire if need.params == ("segment_col",)]


@pytest.mark.parametrize(
    ("feature", "required"),
    [("temporal-stack", {}), ("arhmm", {}), ("extract-templates", {"n_templates": 3})],
)
def test_a_payload_column_list_naming_a_column_the_input_lacks_is_refused(
    feature: str, required: dict[str, JsonValue]
) -> None:
    """``speed-angvel`` declares ``vx`` and no ``nope``, and a list needs both."""
    step: dict[str, JsonValue] = {
        "id": "payload",
        "type": "feature",
        "feature": feature,
        "inputs": [{"step": "speed"}],
        "params": {**required, "columns": ["vx", "nope"]},
    }
    expected = (
        "needs 'nope', and its merged input from speed lacks it. "
        "The tracks input may contain it"
    )

    assert validation_report({"steps": [_SPEED, step]}).problems == (
        Problem("payload", "inputs", expected),
    )


@pytest.mark.parametrize("feature", ["scale-to-cm", "scale-to-bl"])
def test_a_scaled_column_list_naming_a_column_the_input_lacks_is_refused(
    feature: str,
) -> None:
    """``speed-angvel`` declares ``vx`` and no ``nope``, and a list needs both."""
    step: dict[str, JsonValue] = {
        "id": "scale",
        "type": "feature",
        "feature": feature,
        "inputs": [{"step": "speed"}],
        "params": {
            "columns": ["vx", "nope"],
            ("cm_per_pixel" if feature == "scale-to-cm" else "length"): 2.0,
        },
    }
    expected = (
        "needs 'nope', and its merged input from speed lacks it. "
        "The tracks input may contain it"
    )

    assert validation_report({"steps": [_SPEED, step]}).problems == (
        Problem("scale", "inputs", expected),
    )


@pytest.mark.parametrize("feature", AGGREGATES)
def test_a_kept_column_is_a_caution_when_the_tracks_are_among_the_inputs(
    feature: str,
) -> None:
    """The tracks table's columns are not declared, so ``strain`` may be there."""
    inputs: list[JsonValue] = [{"step": "speed"}, TRACKS_INPUT]
    steps = [_SPEED, _aggregate_step("agg", feature, inputs, ["strain"])]

    report = validation_report({"steps": steps})

    assert report.valid, report.problems
    (caution,) = report.cautions
    assert caution.step == "agg"
    assert "'strain' may be missing from its merged input" in caution.message


@pytest.mark.parametrize("feature", AGGREGATES)
def test_a_kept_column_that_the_feature_input_declares_is_not_refused(
    feature: str,
) -> None:
    steps = [_SPEED, _aggregate_step("agg", feature, [{"step": "speed"}], ["vx"])]

    report = validation_report({"steps": steps})

    assert report.valid, report.problems
    assert report.cautions == ()


@pytest.mark.parametrize(
    "declaration", [FrameAggregate, SequenceAggregate, IndividualAggregate]
)
def test_each_subgroup_column_of_a_list_is_named_in_the_wire(
    declaration: type[FrameAggregate | SequenceAggregate | IndividualAggregate],
) -> None:
    """A list in ``subgroup_col`` needs and provides one column per item."""
    params: dict[str, JsonValue] = {
        "columns": ["speed"],
        "subgroup_col": ["strain", "tag"],
    }
    single: dict[str, JsonValue] = {**params, "subgroup_col": "strain"}

    needs = [
        need
        for need in requires_wire(declaration.requires, params)
        if need.params == ("subgroup_col",)
    ]
    (added,) = [
        names
        for names in provided_wire(declaration.provides, params).adds
        if names.params == ("subgroup_col",)
    ]
    (single_need,) = [
        need
        for need in requires_wire(declaration.requires, single)
        if need.params == ("subgroup_col",)
    ]

    assert [need.columns for need in needs] == [("strain",), ("tag",)]
    assert added.columns == ("strain", "tag")
    assert single_need.columns == ("strain",)


def test_a_frame_aggregate_provides_the_columns_it_keeps() -> None:
    """``sequence-aggregate`` below it keeps ``strain`` without a caution of its own."""
    tracks_too: list[JsonValue] = [{"step": "speed"}, TRACKS_INPUT]
    steps = [
        _SPEED,
        _aggregate_step("frame", "frame-aggregate", tracks_too, ["strain"]),
        {
            "id": "sequence",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "frame"}],
            "params": {"columns": ["speed_mean"], "keep_columns": ["strain"]},
        },
    ]

    report = validation_report({"steps": steps})

    assert report.valid, report.problems
    assert [caution.step for caution in report.cautions] == ["frame"]


# --- derive-columns ---------------------------------------------------------

_DERIVED: dict[str, JsonValue] = {
    "columns": [
        {"name": "speed_m", "expr": "speed * 30 / 100"},
        {"name": "speed_half", "expr": "speed_m / 2 + offset"},
    ]
}
"""Two derived columns, the second reading the first and an input column."""


def test_derive_columns_requires_what_its_expressions_read_from_the_input() -> None:
    wire = requires_wire(DeriveColumns.requires, _DERIVED)

    assert [need.columns for need in wire] == [("speed",), ("offset",)]
    assert all(need.params == ("columns",) for need in wire)


def test_derive_columns_provides_every_input_column_and_each_derived_name() -> None:
    wire = provided_wire(DeriveColumns.provides, _DERIVED)

    assert wire.passthrough
    assert not wire.payload_families
    assert [names.columns for names in wire.adds] == [("speed_m", "speed_half")]
    assert wire.adds[0].params == ("columns",)
    assert wire.conditional == ()


def test_derive_columns_output_keeps_the_input_and_guarantees_the_derived_names() -> (
    None
):
    merged = ColumnSet(
        guaranteed=frozenset({"frame", "id", "speed", "offset"}),
        possible=frozenset({"frame", "id", "speed", "offset", "angvel"}),
    )

    output = output_columns(DeriveColumns.provides, merged, _DERIVED)

    assert output.guaranteed == {
        "frame",
        "id",
        "speed",
        "offset",
        "speed_m",
        "speed_half",
    }
    assert output.possible >= output.guaranteed | {"angvel"}


def test_derive_columns_without_columns_provides_no_derived_name() -> None:
    wire = provided_wire(DeriveColumns.provides, {})

    assert wire.passthrough
    assert [names.unknown for names in wire.adds] == [True]


# --- track-coverage ---------------------------------------------------------

_COVERAGE: dict[str, JsonValue] = {
    "rules": [
        {"name": "a", "columns": ["X", "Y"], "mode": "all"},
        {"name": "b", "columns": ["poseX0"], "mode": "any"},
    ],
    "gap_quantiles": [0.95],
    "gap_thresholds": [20],
}
"""Two rules, one over two columns, with quantiles and thresholds set."""

_COVERAGE_FIXED = {"n_ids", "n_frames", "n_frames_with_rows"}
_COVERAGE_RULE = {
    f"{rule}_{suffix}"
    for rule in ("a", "b")
    for suffix in ("frames_all", "frames_none", "n_gaps", "gap_mean", "gap_max")
}


def test_track_coverage_requires_the_frame_the_id_and_every_column_of_every_rule() -> (
    None
):
    wire = requires_wire(TrackCoverage.requires, _COVERAGE)

    assert [need.columns for need in wire] == [
        ("frame",),
        ("id",),
        ("X",),
        ("Y",),
        ("poseX0",),
    ]


def test_track_coverage_names_each_rule_column_and_leaves_the_texts_open() -> None:
    output = output_columns(TrackCoverage.provides, ColumnSet(), _COVERAGE)

    assert output.guaranteed == _COVERAGE_FIXED | _COVERAGE_RULE
    assert output.possible_prefixes == {
        "a_gap_quantile_",
        "b_gap_quantile_",
        "a_gaps_over_",
        "b_gaps_over_",
    }


def test_track_coverage_names_no_open_prefix_without_quantiles_or_thresholds() -> None:
    params = {**_COVERAGE, "gap_quantiles": [], "gap_thresholds": []}

    output = output_columns(TrackCoverage.provides, ColumnSet(), params)

    assert output.guaranteed == _COVERAGE_FIXED | _COVERAGE_RULE
    assert not output.possible_prefixes
    only_quantiles = output_columns(
        TrackCoverage.provides, ColumnSet(), {**params, "gap_quantiles": [0.5]}
    )
    assert only_quantiles.possible_prefixes == {"a_gap_quantile_", "b_gap_quantile_"}


def test_track_coverage_keys_and_time_steps_follow_the_input() -> None:
    bare = output_columns(TrackCoverage.provides, ColumnSet(), _COVERAGE)
    merged = ColumnSet(
        guaranteed=frozenset({"frame", "id", "time", "group", "sequence", "arena"}),
        possible=frozenset({"frame", "id", "time", "group", "sequence", "arena"}),
    )

    full = output_columns(TrackCoverage.provides, merged, _COVERAGE)

    assert not bare.possible & {"time_step_median", "time_step_max", "group", "arena"}
    assert full.possible - bare.possible == {
        "time_step_median",
        "time_step_max",
        "group",
        "sequence",
        "arena",
    }


def test_track_coverage_without_rules_names_no_rule_column() -> None:
    wire = provided_wire(TrackCoverage.provides, {})

    assert [names.unknown for names in wire.adds[3:]] == [True] * 5


# --- payload families -------------------------------------------------------------------

_FAMILIES = Provides(conditional=META_KEPT, payload_families=True)
"""An output named after its input's payload columns, as ``temporal-stack`` writes."""


def test_a_payload_family_is_named_after_each_payload_column_of_the_input() -> None:
    merged = ColumnSet(
        guaranteed=frozenset({"frame", "id", "fps", "speed"}),
        possible=frozenset({"frame", "id", "fps", "speed", "angvel"}),
        guaranteed_prefixes=frozenset({"poseX"}),
        possible_prefixes=frozenset({"poseX", "poseP"}),
    )

    output = output_columns(_FAMILIES, merged, {})

    assert output.guaranteed == {"frame", "id"}
    assert output.guaranteed_prefixes == {"speed", "poseX"}
    assert output.possible_prefixes == {"speed", "angvel", "poseX", "poseP"}
    assert output.admits("speed__t+05")
    assert not output.admits("fps")


@pytest.mark.parametrize(
    ("need", "status"),
    [
        (NamedColumns(payload=True), "guaranteed"),
        (NamedColumns(prefixes=("poseX",)), "guaranteed"),
        (NamedColumns(columns=("speed",)), "possible"),
        (NamedColumns(columns=("speed__pool_mean",)), "possible"),
        (NamedColumns(columns=("vx",)), "absent"),
    ],
)
def test_a_payload_family_meets_a_payload_need_and_guarantees_no_name(
    need: NamedColumns, status: NeedStatus
) -> None:
    merged = ColumnSet(
        guaranteed=frozenset({"frame", "id", "speed"}),
        guaranteed_prefixes=frozenset({"poseX"}),
    )

    assert need_status(need, output_columns(_FAMILIES, merged, {})) == status


def test_payload_families_keep_what_the_input_leaves_open() -> None:
    """Families of an unbounded input are unbounded, and of the tracks unlisted."""
    assert output_columns(_FAMILIES, UNKNOWN_COLUMNS, {}).unbounded

    tracks = tracks_columns(declaration_catalog())
    families = output_columns(_FAMILIES, tracks, {})
    assert families.unlisted
    assert families.vocabulary == tracks.vocabulary
    assert families.admits("poseP0__t+00")


def test_the_catalog_states_payload_families() -> None:
    assert provided_wire(_FAMILIES, {}).payload_families
    assert not provided_wire(Provides(passthrough=True), {}).payload_families


@pytest.mark.parametrize("producer", ["scale-to-cm", "temporal-stack"])
def test_an_output_named_after_its_input_may_feed_a_track_feature(
    producer: str,
) -> None:
    """Its payload families may include ``X`` and ``Y``."""
    catalog = declaration_catalog()

    assert can_connect(
        catalog.entries[producer].produces, catalog.entries["nearest-neighbor"].consumes
    )


def test_a_track_feature_below_a_conversion_in_place_is_not_refused() -> None:
    """``convert`` returns a track-shaped table, which ``speed-angvel`` reads."""
    report = validation_report(
        {
            "steps": [
                {
                    "id": "cm",
                    "type": "feature",
                    "feature": "scale-to-cm",
                    "params": {"mode": "convert"},
                },
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "cm"}],
                },
            ]
        }
    )

    assert report.valid, report.problems
    assert report.unchecked == ()


# --- the wire ---------------------------------------------------------------------------


def test_the_catalog_states_each_feature_s_columns_under_its_defaults() -> None:
    entries = {entry.name: entry for entry in editor_catalog().entries}
    speed = entries["speed-angvel"]

    assert speed.requires is not None
    assert [need.label for need in speed.requires] == [
        "'id'",
        "'X'",
        "'Y'",
        "'time'",
    ]
    assert speed.provides is not None
    assert not speed.provides.passthrough
    assert [names.label for names in speed.provides.adds] == ["'speed'", "'vx'", "'vy'"]
    smoothed = next(
        conditional
        for conditional in speed.provides.conditional
        if conditional.names.columns == ("speed_smooth",)
    )
    assert smoothed.when_param == "smooth_window"

    bins = entries["nn-delta-bins"]
    assert bins.provides is not None
    assert "'Exp'" in [names.label for names in bins.provides.adds]

    tsne = entries["global-tsne"]
    assert tsne.requires is not None
    assert [need.payload for need in tsne.requires] == [True]
    assert tsne.provides is not None
    assert [names.label for names in tsne.provides.adds] == ["'tsne_x'", "'tsne_y'"]

    declarations = declaration_catalog()
    for name, entry in entries.items():
        declared = declarations.get(name)
        assert declared is not None, name
        assert (entry.requires is None) == (declared.requires is None), name
        assert (entry.provides is None) == (declared.provides is None), name


def test_the_cli_prints_cautions_beside_a_valid_verdict() -> None:
    result = runner.invoke(
        app, ["pipeline", "validate", "--recipe", f"@{golden_path(GUPPIES_RECIPE)}"]
    )

    assert result.exit_code == 0, result.output
    assert "This recipe is valid." in result.stdout
    assert result.stderr.count("caution:") == 1
    assert all(f"'{step}'" in result.stderr for step in DELTA_STEPS[1:])


def test_the_cli_json_keeps_one_caution_per_step() -> None:
    result = runner.invoke(
        app,
        [
            "pipeline",
            "validate",
            "--json",
            "--recipe",
            f"@{golden_path(GUPPIES_RECIPE)}",
        ],
    )

    assert result.exit_code == 0, result.output
    steps = [caution["step"] for caution in json.loads(result.stdout)["cautions"]]
    assert steps == list(DELTA_STEPS)


def test_stacked_inputs_guarantee_only_what_each_input_guarantees() -> None:
    """A stack renames nothing: a column is sure when every input has it."""
    sure = frozenset({"frame", "predicted_label"})
    first = ColumnSet(guaranteed=sure, possible=sure | {"extra"})
    second = ColumnSet(guaranteed=sure | {"other"}, possible=sure | {"other"})

    stacked = merged_input([first, second], stack=True)
    joined = merged_input([first, second])

    assert stacked.guaranteed == {"frame", "predicted_label"}
    assert stacked.possible == {"frame", "predicted_label", "extra", "other"}
    assert "predicted_label__1" in joined.guaranteed
    assert "predicted_label__1" not in stacked.possible


def test_one_stacked_input_merges_as_itself() -> None:
    only = ColumnSet(guaranteed=frozenset({"frame", "speed"}))
    assert merged_input([only], stack=True) == merged_input([only])


def test_a_widening_merge_names_each_individual_column_twice() -> None:
    """Validation predicts the ``__id1`` and ``__id2`` columns that the merge writes."""
    pairs = ColumnSet(guaranteed=frozenset({"frame", "id1", "id2", "dist"}))
    individuals = ColumnSet(
        guaranteed=frozenset({"frame", "id", "speed"}),
        possible=frozenset({"frame", "id", "speed", "fps"}),
    )

    widened = merged_input([pairs, individuals], widen=True)

    assert widened.guaranteed == {
        "frame",
        "id1",
        "id2",
        "dist",
        "speed__id1",
        "speed__id2",
    }
    assert "fps" not in widened.possible
    reversed_order = merged_input([individuals, pairs], widen=True)
    assert "speed__id1" not in reversed_order.possible


def test_a_widened_input_is_no_holder_of_the_column_it_widens() -> None:
    """A widening position writes ``speed__id1`` and ``speed__id2``, never ``speed``."""
    pairs = frozenset({"frame", "id1", "id2", "dist"})
    individuals = frozenset({"frame", "id", "speed"})
    later_pairs = frozenset({"frame", "id1", "id2", "speed"})
    inputs = [
        ColumnSet(guaranteed=names, possible=names)
        for names in (pairs, individuals, later_pairs, later_pairs)
    ]

    holders = column_holders(inputs, "speed", widen=True)

    assert holders == [(2, "speed"), (3, "speed__3")]


def _over_tracks(step_id: str, feature: str) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": [TRACKS_INPUT],
        "params": {},
    }


def _stack_of(first: str, second: str) -> Recipe:
    """A ``temporal-stack`` over a pair-level and an individual-level step."""
    steps: list[JsonValue] = [
        _over_tracks("pairs", "pair-position"),
        _over_tracks("speed", "speed-angvel"),
        {
            "id": "stack",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": first}, {"step": second}],
            "params": {},
        },
    ]
    return read_recipe({"steps": steps})


def test_a_recipe_widens_an_individual_input_after_a_pair_input() -> None:
    assert check_recipe(_stack_of("pairs", "speed")) == ()


def test_a_recipe_with_the_individual_input_first_is_refused() -> None:
    problems = check_recipe(_stack_of("speed", "pairs"))

    assert [problem.step for problem in problems] == ["stack"]
    assert "pair-level input first" in problems[0].message


# --- one caution for one finding -------------------------------------------------


def _pose_readers(
    *, wavelet_columns: list[str] | None = None, source_format: str = "calms21_npy"
) -> dict[str, JsonValue]:
    """Converted tracks read by two keypoint features, and a wavelet on one."""
    steps: list[JsonValue] = [
        {
            "id": "tracks",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": source_format},
        },
        {
            "id": "kin",
            "type": "feature",
            "feature": "keypoint-kinematics",
            "inputs": [TRACKS_INPUT],
            "tracks": {"step": "tracks"},
        },
        {
            "id": "pk",
            "type": "feature",
            "feature": "pair-keypoints",
            "inputs": [TRACKS_INPUT],
            "tracks": {"step": "tracks"},
            "params": {"heading": [0, 1]},
        },
    ]
    if wavelet_columns is not None:
        steps.append(
            {
                "id": "wav",
                "type": "feature",
                "feature": "individual-wavelet",
                "inputs": [{"step": "kin"}],
                "params": {"cols": list(wavelet_columns)},
            }
        )
    return {"schema_version": 1, "steps": steps}


def test_each_reader_of_centroid_tracks_keeps_its_pose_caution_until_merged() -> None:
    """The tracks may hold no keypoints, so the pose columns stay a caution.

    ``mosaic_v1`` makes keypoints optional ("a centroid-only tracker emits
    none"), and a converter of it that does not declare keypoints leaves a recipe
    checked with no dataset without a guarantee. A plan reads the tables and
    does. The report keeps one caution per step, which an editor marks at that
    step, and a listing merges them into one.
    """
    report = validation_report(_pose_readers(source_format="ultralytics_tracks"))

    assert report.valid, report.problems
    assert [(c.step, c.where) for c in report.cautions] == [
        ("kin", "inputs"),
        ("pk", "inputs"),
    ]
    assert all(
        "'poseX*', 'poseY*' may be missing" in c.message for c in report.cautions
    )
    (merged,) = merge_cautions(report.cautions)
    assert (merged.step, merged.where) == ("kin", "inputs")
    assert merged.message.endswith("; the same holds for steps 'pk'")


@pytest.mark.parametrize("source_format", sorted(KEYPOINT_CONVERTER_FORMATS))
def test_a_converter_that_declares_keypoints_guarantees_them_to_the_readers_of_its_tracks(
    source_format: str,
) -> None:
    report = validation_report(_pose_readers(source_format=source_format))

    assert report.valid, report.problems
    assert [c for c in report.cautions if "pose" in c.message] == []


def test_a_recipe_over_the_datasets_existing_tracks_keeps_the_pose_caution() -> None:
    recipe = _pose_readers()
    steps = recipe["steps"]
    assert isinstance(steps, list)
    for step in steps:
        if isinstance(step, dict):
            _ = step.pop("tracks", None)

    report = validation_report(recipe)

    assert [(c.step, c.where) for c in report.cautions if "pose" in c.message] == [
        ("kin", "inputs"),
        ("pk", "inputs"),
    ]


def test_a_converter_without_an_explicit_reference_is_not_guessed_at() -> None:
    """A feature that names no tracks step reads whichever variant the entry holds."""
    recipe = _pose_readers()
    steps = recipe["steps"]
    assert isinstance(steps, list)
    first = steps[1]
    assert isinstance(first, dict)
    _ = first.pop("tracks")

    report = validation_report(recipe)

    assert [c.step for c in report.cautions if "pose" in c.message] == ["kin"]


def _world_chain(
    *, source_format: str, source: JsonValue = None
) -> dict[str, JsonValue]:
    """A 3-D convert, a resample and ``pair-world`` reading the resampled tracks.

    The resample reads *source*, the conversion step when ``None``.
    """
    resample_params: dict[str, JsonValue] = {
        "target_fps": 10.0,
        "source_tracks_run_id": {"step": "convert"} if source is None else source,
    }
    return {
        "schema_version": 1,
        "steps": [
            {
                "id": "convert",
                "type": "op",
                "kind": "convert-tracks",
                "params": {"source_format": source_format},
            },
            {
                "id": "resample",
                "type": "op",
                "kind": "resample-tracks",
                "params": resample_params,
            },
            {
                "id": "pairs",
                "type": "feature",
                "feature": "pair-world",
                "inputs": [TRACKS_INPUT],
                "tracks": {"step": "resample"},
                "params": {"front": 0, "rear": 1},
            },
        ],
    }


@pytest.mark.parametrize(
    "source_format", ["zebrafish_3d_workflow_csv", "zebrafish_3d_workflow_h5"]
)
def test_a_3d_convert_resampled_and_read_by_pair_world_draws_no_caution(
    source_format: str,
) -> None:
    report = validation_report(_world_chain(source_format=source_format))

    assert report.valid, report.problems
    assert report.cautions == ()


def test_a_resample_of_a_variant_id_does_not_pass_the_converter_through() -> None:
    report = validation_report(
        _world_chain(
            source_format="zebrafish_3d_workflow_csv",
            source="convert-trex_npz.0.2-aaaaaaaaaa",
        )
    )

    assert [c.step for c in report.cautions] == ["pairs"]
    assert "'Z'" in report.cautions[0].message


def test_a_converter_whose_schema_requires_z_guarantees_it_without_a_declaration() -> (
    None
):
    """``synthetic_3d`` declares no keypoints, and its schema requires ``Z``."""
    recipe = {
        "schema_version": 1,
        "steps": [
            {
                "id": "convert",
                "type": "op",
                "kind": "convert-tracks",
                "params": {"source_format": "synthetic_3d"},
            },
            {
                "id": "need_z",
                "type": "feature",
                "feature": "pair-world",
                "inputs": [TRACKS_INPUT],
                "tracks": {"step": "convert"},
                "params": {"front": 0, "rear": 1},
            },
        ],
    }

    report = validation_report(recipe)

    assert all("'Z'" not in c.message for c in report.cautions), report.cautions
    assert any("poseX*" in c.message for c in report.cautions)


def test_a_caution_for_one_of_several_columns_says_any_and_names_a_few() -> None:
    """The wavelet transforms the ``cols`` present and needs only one of them."""
    columns = [f"{kind}__kp{k}" for kind in ("speed", "vx", "vy") for k in range(7)]

    report = validation_report(_pose_readers(wavelet_columns=columns))

    (caution,) = [c for c in report.cautions if c.step == "wav"]
    assert " or " not in caution.message
    assert caution.message.startswith(
        "any of 'speed__kp0', 'speed__kp1', 'speed__kp2' and 18 more"
    )
    assert "speed__kp6" not in caution.message


def test_a_requirement_of_few_columns_is_still_named_whole() -> None:
    assert NamedColumns(columns=("a", "b", "c")).phrase == "'a' or 'b' or 'c'"
    assert NamedColumns(columns=("a", "b", "c", "d")).phrase == (
        "any of 'a', 'b', 'c' and 1 more"
    )
    assert NamedColumns(columns=("a", "b", "c", "d")).label == (
        "'a' or 'b' or 'c' or 'd'"
    )


def test_cautions_with_one_text_merge_into_one_naming_every_step() -> None:
    cautions = (
        Problem("a", "inputs", "'x' may be missing"),
        Problem("b", "inputs", "'y' may be missing"),
        Problem("c", "inputs", "'x' may be missing"),
        Problem("d", "inputs", "'x' may be missing"),
        Problem("d", "params", "'x' may be missing"),
    )

    assert merge_cautions(cautions) == (
        Problem("a", "inputs", "'x' may be missing; the same holds for steps 'c', 'd'"),
        Problem("b", "inputs", "'y' may be missing"),
        Problem("d", "params", "'x' may be missing"),
    )


# --- symmetric pair columns -----------------------------------------------------------

_PAIR_KEYS = frozenset({"frame", "id1", "id2", "perspective"})

_SYMMETRIC_PAIRS = Provides(
    adds=(
        *(Column(name) for name in sorted(_PAIR_KEYS)),
        Column("dist"),
        Column("heading"),
    ),
    symmetric=(Column("dist"),),
)
"""A pair feature whose ``dist`` holds one value on both rows of a pair."""


def _pairs(*, symmetric: frozenset[str] = frozenset(), mirrored: bool) -> ColumnSet:
    """Pair rows with a ``dist`` column, declared symmetric or not."""
    columns = _PAIR_KEYS | {"dist"}
    return ColumnSet(
        guaranteed=columns, possible=columns, symmetric=symmetric, mirrored=mirrored
    )


def _pair_recipe(*steps: dict[str, JsonValue]) -> Recipe:
    """``pair-position`` over the tracks, then *steps*."""
    return read_recipe({"steps": [_over_tracks("pairs", "pair-position"), *steps]})


def test_a_declared_symmetric_column_propagates_through_passthrough() -> None:
    pairs = output_columns(_SYMMETRIC_PAIRS, ColumnSet(), {})
    through = output_columns(
        Provides(passthrough=True, adds=(Column("speed"),)), pairs, {}
    )
    rewritten = output_columns(
        Provides(passthrough=True, adds=(Column("dist"),)), pairs, {}
    )

    assert pairs.is_symmetric("dist")
    assert not pairs.is_symmetric("heading")
    assert pairs.mirrored
    assert through.is_symmetric("dist")
    assert through.mirrored
    assert not rewritten.is_symmetric("dist")
    assert resolved_columns(_pair_recipe())["pairs"].is_symmetric("AB_dist")


def test_a_payload_family_of_a_symmetric_column_is_symmetric() -> None:
    stack: dict[str, JsonValue] = {
        "id": "stack",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "pairs"}],
        "params": {},
    }

    columns = resolved_columns(_pair_recipe(stack))["stack"]

    assert columns.is_symmetric("AB_dist__pool_mean")
    assert not columns.is_symmetric("A_speed__pool_mean")
    assert columns.mirrored


def test_a_widened_column_is_not_symmetric() -> None:
    individuals = ColumnSet(
        guaranteed=frozenset({"frame", "id", "speed"}),
        symmetric=frozenset({"speed"}),
    )

    widened = merged_input(
        [_pairs(symmetric=frozenset({"dist"}), mirrored=True), individuals],
        widen=True,
    )

    assert widened.is_symmetric("dist")
    assert not widened.is_symmetric("speed__id1")
    assert not widened.is_symmetric("speed__id2")
    assert widened.mirrored


def test_a_renamed_column_keeps_its_symmetry() -> None:
    directional = _pairs(mirrored=True)
    symmetric = _pairs(symmetric=frozenset({"dist"}), mirrored=True)

    later = merged_input([directional, symmetric])
    first = merged_input([symmetric, directional])

    assert later.is_symmetric("dist__1")
    assert not later.is_symmetric("dist")
    assert first.is_symmetric("dist")
    assert not first.is_symmetric("dist__1")


def test_an_undeclared_input_has_no_symmetric_column() -> None:
    pairs = output_columns(_SYMMETRIC_PAIRS, ColumnSet(), {})

    undeclared = output_columns(None, pairs, {})
    merged = merged_input([pairs, UNKNOWN_COLUMNS])

    assert not undeclared.is_symmetric("dist")
    assert not undeclared.mirrored
    assert merged.is_symmetric("dist")
    assert not merged.mirrored


def test_a_merge_is_mirrored_only_when_every_pair_input_is() -> None:
    mirrored = _pairs(mirrored=True)
    unmirrored = _pairs(mirrored=False)
    individuals = ColumnSet(guaranteed=frozenset({"frame", "id", "speed"}))

    assert merged_input([mirrored, mirrored]).mirrored
    assert not merged_input([mirrored, unmirrored]).mirrored
    assert not merged_input([unmirrored, mirrored]).mirrored
    assert merged_input([mirrored, individuals]).mirrored
    assert merged_input([mirrored, mirrored], stack=True).mirrored
    assert not merged_input([mirrored, unmirrored], stack=True).mirrored


def test_a_family_writer_keeps_its_input_mirrored() -> None:
    assert output_columns(_FAMILIES, _pairs(mirrored=True), {}).mirrored
    assert not output_columns(_FAMILIES, _pairs(mirrored=False), {}).mirrored
    assert not output_columns(
        Provides(adds=(Column("frame"),)), _pairs(mirrored=True), {}
    ).mirrored


def test_a_family_of_a_symmetric_column_names_only_its_own_members() -> None:
    """``distance`` is symmetric, and ``distance_from_centroid`` is another column.

    A family is the column itself and the names under ``<column>__``, so a
    widened individual measurement whose name begins with ``distance`` is no
    member of it.
    """
    steps: list[JsonValue] = [
        _over_tracks("facing", "pair-facing"),
        {
            "id": "first_stack",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "facing"}],
            "params": {},
        },
        _over_tracks("speed", "speed-angvel"),
        {
            "id": "groups",
            "type": "feature",
            "feature": "ffgroups-metrics",
            "inputs": [TRACKS_INPUT, {"step": "speed"}],
            "params": {},
        },
        {
            "id": "second_stack",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "first_stack"}, {"step": "groups"}],
            "params": {},
        },
        {
            "id": "total",
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": [{"step": "second_stack"}],
            "params": {
                "columns": ["distance_from_centroid__id1__pool_mean"],
                "aggs": ["sum"],
            },
        },
    ]
    recipe = read_recipe({"steps": steps})

    stacked = resolved_columns(recipe)["second_stack"]

    assert stacked.is_symmetric("distance__pool_mean")
    assert not stacked.is_symmetric("distance_from_centroid__id1__pool_mean")
    assert pair_rules(recipe) == {"total": "each_perspective"}


# --- a family that the data decides ----------------------------------------------------

_SHARES = ParamColumn(
    "columns", suffixes="aggs", families=("share",), members="categories"
)
"""``<column>_<agg>`` per aggregation, with ``share`` naming ``<column>_share_<member>``."""

_SHARE_PARAMS: dict[str, JsonValue] = {
    "columns": ["a"],
    "aggs": ["mean", "share"],
    "categories": None,
}


def _shares(*, conditional: str = "") -> Provides:
    """A step writing :data:`_SHARES`, always or under a params field."""
    if conditional:
        return Provides(conditional=(Conditional(_SHARES, when_param=conditional),))
    return Provides(adds=(_SHARES,))


def test_a_family_whose_members_the_data_decides_is_possible_and_not_guaranteed() -> (
    None
):
    output = output_columns(_shares(), ColumnSet(), _SHARE_PARAMS)

    assert output.guaranteed == {"a_mean"}
    assert output.guaranteed_prefixes == frozenset()
    assert output.possible_prefixes == {"a_share_"}
    assert output.admits("a_share_x")
    assert need_status(NamedColumns(columns=("a_share_x",)), output) == "possible"
    assert need_status(NamedColumns(columns=("a_mean",)), output) == "guaranteed"


def test_a_family_with_listed_members_is_guaranteed_by_member() -> None:
    values: dict[str, JsonValue] = {**_SHARE_PARAMS, "categories": ["x"]}

    output = output_columns(_shares(), ColumnSet(), values)

    assert output.guaranteed == {"a_mean", "a_share_x"}
    assert output.possible_prefixes == frozenset()
    assert need_status(NamedColumns(columns=("a_share_x",)), output) == "guaranteed"


@pytest.mark.parametrize(
    ("flag", "prefixes"),
    [(False, frozenset[str]()), (True, frozenset({"a_share_"}))],
)
def test_a_conditional_family_is_possible_only_when_its_condition_may_hold(
    flag: bool, prefixes: frozenset[str]
) -> None:
    values = {**_SHARE_PARAMS, "roi": flag}

    output = output_columns(_shares(conditional="roi"), ColumnSet(), values)

    assert output.possible_prefixes == prefixes
    assert output.guaranteed_prefixes == frozenset()


def test_a_conditional_family_with_an_unread_condition_is_possible() -> None:
    output = output_columns(_shares(conditional="roi"), ColumnSet(), _SHARE_PARAMS)

    assert output.possible_prefixes == {"a_share_"}


def test_the_wire_lists_a_possible_family_as_an_unconditional_entry_after_the_rest() -> (
    None
):
    provides = Provides(
        adds=(_SHARES,),
        conditional=(Conditional(Column("z"), when_param="roi"),),
    )

    wire = provided_wire(provides, _SHARE_PARAMS)

    [added] = wire.adds
    assert added.columns == ("a_mean",)
    assert added.prefixes == ()
    assert added.label == "'a_mean'"
    first, family = wire.conditional
    assert first.names.columns == ("z",)
    assert family.names.prefixes == ("a_share_",)
    assert family.names.columns == ()
    assert family.names.label == "'a_share_*'"
    assert family.when_param == ""
    assert family.when_present is None


def test_the_wire_gives_a_conditional_family_the_condition_of_its_reference() -> None:
    provides = Provides(
        conditional=(Conditional(_SHARES, when_param="roi", when_present=Column("z")),)
    )

    wire = provided_wire(provides, _SHARE_PARAMS)

    own, family = wire.conditional
    assert own.names.columns == ("a_mean",)
    assert own.names.prefixes == ()
    assert family.names.prefixes == ("a_share_",)
    assert family.names.columns == ()
    assert family.when_param == "roi"
    assert family.when_present is not None
    assert family.when_present.columns == ("z",)


# --- a column written while a params field holds a value ---------------------------

_BLENDED = Provides(
    conditional=(Conditional(Column("z"), when_param="blend", when_equals="classes"),)
)
"""One column, written while ``blend`` is ``"classes"``."""


@pytest.mark.parametrize(
    ("values", "guaranteed", "possible"),
    [
        ({"blend": "classes"}, True, True),
        ({"blend": ["behaviors", "classes"]}, True, True),
        ({"blend": "behaviors"}, False, False),
        ({"blend": ["behaviors"]}, False, False),
        ({"blend": None}, False, False),
        ({}, False, True),
    ],
    ids=["holds", "list-holds", "other", "list-lacks", "unset", "unread"],
)
def test_a_column_on_a_value_is_met_unmet_or_undecided_as_the_field_reads(
    values: dict[str, JsonValue], guaranteed: bool, possible: bool
) -> None:
    output = output_columns(_BLENDED, ColumnSet(), values)

    assert ("z" in output.guaranteed) is guaranteed
    assert output.admits("z") is possible


def test_a_column_on_a_set_field_is_met_by_any_value() -> None:
    provides = Provides(conditional=(Conditional(Column("z"), when_param="blend"),))

    output = output_columns(provides, ColumnSet(), {"blend": "behaviors"})

    assert "z" in output.guaranteed


_NESTED = Provides(
    conditional=(Conditional(Column("z"), when_param="interpolation.keep_untracked"),)
)
"""One column, written while a field of a nested params model is set."""


@pytest.mark.parametrize(
    ("values", "guaranteed", "possible"),
    [
        ({"interpolation": {"keep_untracked": True}}, True, True),
        ({"interpolation": {"keep_untracked": False}}, False, False),
        ({"interpolation": {}}, False, True),
        ({}, False, True),
    ],
    ids=["set", "unset", "field-unread", "unread"],
)
def test_a_column_on_a_nested_field_reads_the_field_inside_its_model(
    values: dict[str, JsonValue], guaranteed: bool, possible: bool
) -> None:
    output = output_columns(_NESTED, ColumnSet(), values)

    assert ("z" in output.guaranteed) is guaranteed
    assert output.admits("z") is possible


def test_a_condition_on_a_nested_field_reads_the_params_field_it_starts_at() -> None:
    assert contract_fields((), _NESTED) == {"interpolation"}


def test_the_wire_carries_the_value_in_the_entry_and_in_its_family_entry() -> None:
    provides = Provides(
        adds=(_SHARES,),
        conditional=(
            Conditional(_SHARES, when_param="blend", when_equals="classes"),
            Conditional(Column("z"), when_param="roi"),
        ),
    )

    wire = provided_wire(provides, _SHARE_PARAMS)

    by_value, by_set, from_adds, from_value = wire.conditional
    assert by_value.names.columns == ("a_mean",)
    assert (by_value.when_param, by_value.when_equals) == ("blend", "classes")
    assert (by_set.when_param, by_set.when_equals) == ("roi", None)
    assert from_adds.names.prefixes == ("a_share_",)
    assert (from_adds.when_param, from_adds.when_equals) == ("", None)
    assert from_value.names.prefixes == ("a_share_",)
    assert (from_value.when_param, from_value.when_equals) == ("blend", "classes")


def _blend_provider(provides: Provides) -> list[ColumnProvider]:
    entries = dict(declaration_catalog().entries)
    entries["heading"] = replace(
        entries["heading"], provides=provides, param_defaults={"blend": "classes"}
    )
    return list(
        providers_of(
            NamedColumns(columns=("z",)),
            DeclarationCatalog(entries=entries),
            ColumnSet(),
        )
    )


def test_a_provider_on_a_value_names_the_value_and_a_provider_on_a_set_field_does_not() -> (
    None
):
    [by_value] = _blend_provider(_BLENDED)
    [by_set] = _blend_provider(
        Provides(conditional=(Conditional(Column("z"), when_param="blend"),))
    )

    assert (by_value.when_param, by_value.when_equals) == ("blend", "classes")
    assert provider_phrase(by_value) == "heading (when blend is classes)"
    assert by_set.when_equals is None
    assert provider_phrase(by_set) == "heading (when blend is set)"


def test_the_wire_adds_no_entry_for_a_family_with_listed_members() -> None:
    values: dict[str, JsonValue] = {**_SHARE_PARAMS, "categories": ["x"]}

    wire = provided_wire(_shares(), values)

    assert wire.adds[0].columns == ("a_mean", "a_share_x")
    assert wire.conditional == ()


def test_a_family_that_the_data_decides_is_a_rewritten_family() -> None:
    """A passthrough keeps a symmetric ``a_share_x`` only when the step writes no such family."""
    merged = ColumnSet(
        guaranteed=frozenset({"frame", "id1", "id2", "perspective", "a_share_x"}),
        symmetric=frozenset({"a_share_x"}),
        symmetric_prefixes=frozenset({"a_share_"}),
        mirrored=True,
    )
    provides = Provides(adds=(_SHARES,), passthrough=True)

    output = output_columns(provides, merged, _SHARE_PARAMS)

    assert not output.is_symmetric("a_share_x")
    assert output.symmetric_prefixes == frozenset()


def test_a_provider_is_found_through_its_possible_family() -> None:
    catalog = _payload_catalog()
    entries = dict(catalog.entries)
    entries["heading"] = replace(
        entries["heading"], provides=_shares(), param_defaults=_SHARE_PARAMS
    )
    need = NamedColumns(columns=("a_share_x",))

    found = providers_of(
        need, DeclarationCatalog(entries=entries), ColumnSet(), besides=""
    )

    assert [provider.feature for provider in found] == ["heading"]


def test_a_family_is_a_label_of_a_condition_that_names_it() -> None:
    entries = dict(declaration_catalog().entries)
    entries["heading"] = replace(
        entries["heading"],
        provides=Provides(
            conditional=(Conditional(Column("z"), when_present=_SHARES),)
        ),
        param_defaults=_SHARE_PARAMS,
    )

    [found] = providers_of(
        NamedColumns(columns=("z",)),
        DeclarationCatalog(entries=entries),
        ColumnSet(),
    )

    assert found.when_present == ("a_mean", "a_share_*")


def test_a_duration_only_step_reads_pair_rows_once_when_the_column_is_symmetric() -> (
    None
):
    merged = _pairs(symmetric=frozenset({"dist"}), mirrored=True)

    assert pair_rule_read(merged, ["dist"], ["duration"], "auto", None) == "once"
    assert pair_rule_read(merged, ["dist"], ["mean"], "auto", None) is None


def test_subsets_and_a_filter_each_make_auto_read_every_row() -> None:
    merged = _pairs(symmetric=frozenset({"dist"}), mirrored=True)

    def read(*, filter_expr: str | None, has_subsets: bool) -> object:
        return pair_rule_read(
            merged,
            ["dist"],
            ["count"],
            "auto",
            filter_expr,
            has_subsets=has_subsets,
        )

    assert read(filter_expr=None, has_subsets=False) == "once"
    assert read(filter_expr="id1 < 3", has_subsets=False) == "each_perspective"
    assert read(filter_expr=None, has_subsets=True) == "each_perspective"
    written = pair_rule_read(
        merged, ["dist"], ["count"], "once", None, has_subsets=True
    )
    assert written == "once"


def test_a_duration_step_over_a_symmetric_pair_column_resolves_auto_to_once() -> None:
    recipe = _pair_recipe(
        {
            "id": "total",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "pairs"}],
            "params": {"columns": ["AB_dist"], "aggs": ["duration"]},
        }
    )

    assert check_recipe(recipe) == ()
    assert pair_rules(recipe) == {"total": "once"}


# --- duration and share ----------------------------------------------------------------

_REGION = Roi(name="disc", shape=CircleShape(cx=50.0, cy=50.0, r=10.0))


def _regions_then_aggregate(
    aggs: list[JsonValue], categories: list[JsonValue] | None = None
) -> Recipe:
    """``roi-occupancy`` over the tracks, then ``sequence-aggregate`` of its ``roi``."""
    params: dict[str, JsonValue] = {"columns": ["roi"], "aggs": aggs}
    if categories is not None:
        params["categories"] = categories
    return read_recipe(
        {
            "steps": [
                {
                    "id": "regions",
                    "type": "feature",
                    "feature": "roi-occupancy",
                    "inputs": [TRACKS_INPUT],
                    "params": {"rois": [_REGION.model_dump(mode="json")]},
                },
                {
                    "id": "summary",
                    "type": "feature",
                    "feature": "sequence-aggregate",
                    "inputs": [{"step": "regions"}],
                    "params": params,
                },
            ]
        }
    )


def _roi_step(params: dict[str, JsonValue]) -> Recipe:
    return read_recipe(
        {
            "steps": [
                {
                    "id": "regions",
                    "type": "feature",
                    "feature": "roi-occupancy",
                    "inputs": [TRACKS_INPUT],
                    "params": params,
                }
            ]
        }
    )


def test_the_angle_without_regions_guarantees_its_columns_and_no_region_family() -> (
    None
):
    recipe = _roi_step({"center_angle": True})

    assert check_recipe(recipe) == ()
    columns = resolved_columns(recipe)["regions"]

    assert {"frame", "id", "arena_center_angle", "arena_center_angle_step"} <= (
        columns.guaranteed
    )
    assert not columns.admits("in_disc")
    assert not columns.admits("dist_disc")
    assert not columns.admits("roi")


def test_regions_without_the_angle_guarantee_their_families_and_no_angle() -> None:
    recipe = _roi_step({"rois": [_REGION.model_dump(mode="json")]})

    columns = resolved_columns(recipe)["regions"]

    assert {"in_", "dist_"} <= columns.guaranteed_prefixes
    assert "roi" in columns.guaranteed
    assert not columns.admits("arena_center_angle")
    assert not columns.admits("arena_center_angle_step")


def test_regions_with_the_angle_guarantee_both() -> None:
    recipe = _roi_step(
        {"rois": [_REGION.model_dump(mode="json")], "center_angle": True}
    )

    columns = resolved_columns(recipe)["regions"]

    assert {"in_", "dist_"} <= columns.guaranteed_prefixes
    assert {
        "roi",
        "arena_center_angle",
        "arena_center_angle_step",
    } <= columns.guaranteed


def test_the_angle_needs_the_frame_and_id_columns_and_regions_alone_do_not() -> None:
    requires = declared_requires(RoiOccupancy)
    assert requires is not None

    def labels(params: dict[str, object]) -> set[str]:
        feature = RoiOccupancy(params=params)
        values = param_values(feature.params, contract_fields(requires, None))
        return {need.label for need in needs_of(requires, values)}

    regions: dict[str, object] = {"rois": [_REGION.model_dump(mode="json")]}

    assert {"'frame'", "'id'"} <= labels({**regions, "center_angle": True})
    assert not {"'frame'", "'id'"} & labels(regions)


def test_a_share_with_categories_guarantees_each_listed_column() -> None:
    recipe = _regions_then_aggregate(["share"], ["disc", "none"])

    assert check_recipe(recipe) == ()
    columns = resolved_columns(recipe)["summary"]

    assert {"roi_share_disc", "roi_share_none"} <= columns.guaranteed
    assert columns.guaranteed_prefixes == frozenset()
    assert "roi_share_" not in columns.possible_prefixes
    assert not columns.admits("roi_share_other")


def test_a_share_without_categories_leaves_its_columns_a_possible_family() -> None:
    columns = resolved_columns(_regions_then_aggregate(["mean", "share"]))["summary"]

    assert "roi_mean" in columns.guaranteed
    assert columns.guaranteed_prefixes == frozenset()
    assert "roi_share_" in columns.possible_prefixes
    assert columns.admits("roi_share_disc")


def test_a_duration_column_is_guaranteed_like_any_other_aggregation() -> None:
    columns = resolved_columns(_regions_then_aggregate(["duration"]))["summary"]

    assert "roi_duration" in columns.guaranteed


def test_the_predicted_columns_hold_for_an_entry_whose_roi_is_null_throughout() -> None:
    """Without ``categories`` a null column writes no share column, which is declared."""
    recipe = _regions_then_aggregate(["share"])
    frame = pd.DataFrame(
        {
            "group": ["g"] * 3,
            "sequence": ["s"] * 3,
            "frame": [0, 1, 2],
            "time": [0.0, 0.1, 0.2],
            "id": [0, 0, 0],
            "in_disc": pd.array([pd.NA] * 3, dtype="boolean"),
            "dist_disc": [math.nan] * 3,
            "roi": pd.Series([None] * 3, dtype=object),
        }
    )

    output = SequenceAggregate(params={"columns": ["roi"], "aggs": ["share"]}).apply(
        frame
    )

    assert list(output.columns) == ["group", "sequence"]
    assert_writes_declared_columns(
        "sequence-aggregate", resolved_columns(recipe)["summary"], output
    )


@pytest.mark.parametrize("aggs", [["duration"], ["share"]])
def test_duration_and_share_over_an_input_without_time_are_refused_naming_time(
    aggs: list[JsonValue],
) -> None:
    """``individual-aggregate`` writes one row per individual and no ``time``."""
    steps: list[JsonValue] = [
        {
            "id": "individuals",
            "type": "feature",
            "feature": "individual-aggregate",
            "inputs": [TRACKS_INPUT],
            "params": {"columns": ["id"], "aggs": ["mean"]},
        },
        {
            "id": "summary",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "individuals"}],
            "params": {"columns": ["id_mean"], "aggs": aggs},
        },
    ]

    (problem,) = check_recipe(read_recipe({"steps": steps}))

    assert problem.step == "summary"
    assert "'time'" in problem.message


def test_the_other_aggregations_over_an_input_without_time_are_not_refused() -> None:
    steps: list[JsonValue] = [
        {
            "id": "individuals",
            "type": "feature",
            "feature": "individual-aggregate",
            "inputs": [TRACKS_INPUT],
            "params": {"columns": ["id"], "aggs": ["mean"]},
        },
        {
            "id": "summary",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "individuals"}],
            "params": {"columns": ["id_mean"], "aggs": ["mean", "sum"]},
        },
    ]

    assert check_recipe(read_recipe({"steps": steps})) == ()


# --- a time filter reads the time column -----------------------------------------


def _filtered_aggregate(run: dict[str, JsonValue]) -> Recipe:
    """``sequence-aggregate`` over ``social-motion-summary``, whose rows hold no time."""
    return Recipe.model_validate(
        {
            "steps": [
                {"id": "speed", "type": "feature", "feature": "speed-angvel"},
                {
                    "id": "summary",
                    "type": "feature",
                    "feature": "social-motion-summary",
                    "inputs": [{"step": "speed"}],
                },
                {
                    "id": "late",
                    "type": "feature",
                    "feature": "sequence-aggregate",
                    "inputs": [{"step": "summary"}],
                    "params": {"columns": ["speed_cv"]},
                    "run": run,
                },
            ]
        }
    )


@pytest.mark.parametrize("boundary", ["filter_start_time", "filter_end_time"])
def test_a_time_filter_over_an_input_without_time_is_a_problem_at_the_filter(
    boundary: str,
) -> None:
    problems = check_recipe(_filtered_aggregate({boundary: 1.0}))

    (problem,) = problems
    assert (problem.step, problem.where) == ("late", f"run.{boundary}")
    assert "'time'" in problem.message
    assert "filter_start_frame" in problem.message


def test_a_time_filter_over_the_tracks_is_not_a_problem() -> None:
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "run": {"filter_start_time": 1.0, "filter_end_time": 5.0},
                }
            ]
        }
    )

    assert check_recipe(recipe) == ()


def test_a_frame_filter_over_an_input_without_time_is_not_a_problem() -> None:
    assert check_recipe(_filtered_aggregate({"filter_start_frame": 3})) == ()


# --- neighbor-delta-response -------------------------------------------------------

_BASE_OUTPUT = {
    "frame",
    "id1",
    "id2",
    "perspective",
    "neighbor_x",
    "neighbor_y",
    "neighbor_dist",
    "neighbor_rank",
}
_DELTA_OUTPUT = {"dx", "dy", "dt", "dangle", "dspeed"}
_PAIR_INPUT = ColumnSet(
    guaranteed=frozenset({"frame", "id", "X", "Y", "ANGLE", "time", "speed"}),
    possible=frozenset({"frame", "id", "X", "Y", "ANGLE", "time", "speed"}),
)


def _neighbor_output(**params: object) -> ColumnSet:
    feature = NeighborDeltaResponse(params=params)
    values = param_values(feature.params, type(feature.params).model_fields)
    return output_columns(NeighborDeltaResponse.provides, _PAIR_INPUT, values)


def test_neighbor_delta_response_default_params_write_the_original_columns() -> None:
    output = _neighbor_output()

    assert output.guaranteed == _BASE_OUTPUT | _DELTA_OUTPUT | {"time"}
    assert output.possible == output.guaranteed


def test_neighbor_delta_response_without_the_delta_writes_no_delta_column() -> None:
    output = _neighbor_output(delta_response=False)

    assert output.guaranteed == _BASE_OUTPUT | {"time"}
    assert not output.possible & _DELTA_OUTPUT


@pytest.mark.parametrize(
    ("param", "columns"),
    [
        ("response_cols", {"response_par", "response_perp"}),
        ("partner_cols", {"partner_par", "partner_perp", "partner_norm"}),
    ],
)
def test_neighbor_delta_response_writes_a_vector_projection_only_when_its_list_is_set(
    param: str, columns: set[str]
) -> None:
    unset = _neighbor_output()
    named = _neighbor_output(**{param: ["vx", "vy"]})

    assert not unset.possible & columns
    assert named.guaranteed - unset.guaranteed == columns


def test_neighbor_delta_response_writes_each_neighbor_column_for_both_roles() -> None:
    unset = _neighbor_output()
    empty = _neighbor_output(neighbor_columns=[])
    named = _neighbor_output(neighbor_columns=["heading_deg", "speed"])

    assert empty == unset
    assert named.guaranteed - unset.guaranteed == {
        "heading_deg",
        "neighbor_heading_deg",
        "speed",
        "neighbor_speed",
    }


_BINNED: dict[str, JsonValue] = {
    "columns": ["a"],
    "value_bins": [
        {"column": "b", "edges": [0, 1]},
        {"column": "c", "edges": {"linspace": ["-pi", "pi", 5]}},
    ],
}


@pytest.mark.parametrize(
    "declaration", [FrameAggregate, SequenceAggregate, IndividualAggregate]
)
def test_an_aggregate_requires_each_binned_column_and_provides_its_bin_key(
    declaration: type[FrameAggregate | SequenceAggregate | IndividualAggregate],
) -> None:
    plain: dict[str, JsonValue] = {"columns": ["a"]}

    def needs(params: dict[str, JsonValue]) -> list[tuple[str, ...]]:
        return [
            need.columns
            for need in requires_wire(declaration.requires, params)
            if need.params == ("value_bins",) and need.columns
        ]

    def added(params: dict[str, JsonValue]) -> list[tuple[str, ...]]:
        return [
            names.columns
            for names in provided_wire(declaration.provides, params).adds
            if names.params == ("value_bins",) and names.columns
        ]

    assert needs(plain) == [] == added(plain)
    assert needs({**plain, "value_bins": None}) == []
    assert added({**plain, "value_bins": None}) == []
    assert needs(_BINNED) == [("b",), ("c",)]
    assert added(_BINNED) == [("b_bin", "c_bin")]


def test_an_aggregate_writes_the_bin_key_of_each_binned_column_only_when_set() -> None:
    def output(params: dict[str, JsonValue]) -> ColumnSet:
        return output_columns(SequenceAggregate.provides, ColumnSet(), params)

    unset = output({"columns": ["a"], "aggs": ["mean"]})
    binned = output({**_BINNED, "aggs": ["mean"]})

    assert not unset.possible & {"b_bin", "c_bin"}
    assert binned.guaranteed - unset.guaranteed == {"b_bin", "c_bin"}


_QUANTILES: dict[str, JsonValue] = {
    "columns": ["a", "b"],
    "aggs": ["mean", "quantile"],
    "quantiles": [0.5, 0.995],
    **{"value_bins": _BINNED["value_bins"]},
}


@pytest.mark.parametrize(
    "declaration", [FrameAggregate, SequenceAggregate, IndividualAggregate]
)
def test_an_aggregate_provides_the_closed_columns_and_the_open_quantile_prefixes(
    declaration: type[FrameAggregate | SequenceAggregate | IndividualAggregate],
) -> None:
    def wired(params: dict[str, JsonValue]) -> tuple[tuple[str, ...], list[str]]:
        provided = provided_wire(declaration.provides, params)
        (named,) = [
            names for names in provided.adds if names.params[:2] == ("columns", "aggs")
        ]
        assert named.prefixes == ()
        open_prefixes = [
            prefix
            for entry in provided.conditional
            if not entry.when_param
            for prefix in entry.names.prefixes
        ]
        return named.columns, open_prefixes

    columns, open_prefixes = wired(_QUANTILES)
    plain, no_prefixes = wired({**_QUANTILES, "aggs": ["mean"], "quantiles": None})

    assert columns == ("a_mean", "b_mean")
    assert open_prefixes == ["a_quantile_", "b_quantile_"]
    assert plain == ("a_mean", "b_mean")
    assert no_prefixes == []


def test_an_aggregate_with_quantiles_writes_its_means_and_leaves_the_texts_open() -> (
    None
):
    output = output_columns(SequenceAggregate.provides, ColumnSet(), _QUANTILES)

    assert {"a_mean", "b_mean", "b_bin", "c_bin"} <= output.guaranteed
    assert {"a_quantile_", "b_quantile_"} <= output.possible_prefixes
    assert not any(
        name.startswith(("a_quantile", "b_quantile")) for name in output.guaranteed
    )
    assert not output.possible_prefixes & {"c_quantile_"}
    unset = output_columns(
        SequenceAggregate.provides, ColumnSet(), {**_QUANTILES, "aggs": ["mean"]}
    )
    assert not unset.possible_prefixes


def test_a_step_binning_a_column_its_input_lacks_is_refused() -> None:
    step: dict[str, JsonValue] = {
        "id": "agg",
        "type": "feature",
        "feature": "sequence-aggregate",
        "inputs": [{"step": "speed"}],
        "params": {
            "columns": ["speed"],
            "value_bins": [{"column": "nope", "edges": [0, 1]}],
        },
    }
    expected = (
        "needs 'nope', and its merged input from speed lacks it. "
        "The tracks input may contain it"
    )

    assert validation_report({"steps": [_SPEED, step]}).problems == (
        Problem("agg", "inputs", expected),
    )


def test_a_symmetric_column_bin_keeps_auto_at_once_other_bins_read_all_rows() -> None:
    merged = _pairs(symmetric=frozenset({"dist", "gap"}), mirrored=True)

    def read(*bins: str) -> object:
        return pair_rule_read(
            merged, ["dist"], ["count"], "auto", None, bin_columns=bins
        )

    assert read() == "once"
    assert read("gap") == "once"
    assert read("gap", "dist") == "once"
    assert read("id1") == "each_perspective"
    assert read("gap", "heading") == "each_perspective"
    assert read("absent") == "each_perspective"
    written = pair_rule_read(
        merged, ["dist"], ["count"], "once", None, bin_columns=("id1",)
    )
    assert written == "once"
    assert pair_rule_read(merged, ["dist"], ["mean"], "auto", None) is None


# --- the merge's summary keys, as validation names the merged input ------------


def _run_columns(tmp_path: Path, *tables: Collection[str]) -> frozenset[str]:
    """The columns that the merge writes for one row per table of these columns."""
    paths: list[Path] = []
    for position, names in enumerate(tables):
        path = tmp_path / f"{position}.parquet"
        pd.DataFrame({name: ["a"] for name in sorted(names)}).to_parquet(path)
        paths.append(path)
    merged = load_entry_data(stored_specs(*paths))
    assert merged is not None
    return frozenset(merged.columns)


def _outputs(*steps: dict[str, JsonValue]) -> dict[str, ColumnSet]:
    return resolved_columns(read_recipe({"steps": [_SPEED, *steps]}))


def _binned(step_id: str, feature: str) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": [{"step": "speed"}],
        "params": {"columns": ["speed"], "aggs": ["mean"], "bin_s": 10},
    }


def test_a_collided_summary_key_is_one_column_of_the_merged_input() -> None:
    per_id = _columns_of("bin_start", "bin_end", "id", "speed")
    collective = _columns_of("bin_start", "bin_end", "n")

    merged = merged_input([per_id, collective])

    assert merged.guaranteed == {"bin_start", "bin_end", "id", "speed", "n"}


def _columns_of(*names: str, possible: Collection[str] = ()) -> ColumnSet:
    return ColumnSet(
        guaranteed=frozenset(names), possible=frozenset(names) | frozenset(possible)
    )


def test_a_summary_key_that_a_cross_join_consumer_does_not_join_is_numbered() -> None:
    rows = _columns_of("frame", "id", "arena")
    other = _columns_of("frame", "id", "arena", "speed")

    merged = merged_input([rows, other], cross_join=True)

    assert merged.guaranteed == {"frame", "id", "arena", "arena__1", "speed"}


def test_a_summary_key_that_a_widening_merge_names_per_individual_is_not_a_key() -> (
    None
):
    pairs = _columns_of("frame", "id1", "id2", "arena")
    individuals = _columns_of("frame", "id", "arena", "speed")

    merged = merged_input([pairs, individuals], widen=True)

    assert {"arena__id1", "arena__id2"} <= merged.guaranteed


def test_a_summary_key_possible_on_both_sides_is_never_numbered() -> None:
    """The run joins ``arena`` where both tables have it, and keeps it where one does."""
    first = _columns_of("frame", "id", "x", possible={"arena"})
    second = _columns_of("frame", "y", possible={"arena"})

    merged = merged_input([first, second])

    assert merged.guaranteed == {"frame", "id", "x", "y"}
    assert "arena" in merged.possible
    assert "arena__1" not in merged.possible


def test_a_summary_key_guaranteed_on_one_side_alone_is_guaranteed_once() -> None:
    first = _columns_of("frame", "id", "arena")
    second = _columns_of("frame", "y", possible={"arena"})

    merged = merged_input([first, second])

    assert merged.guaranteed == {"frame", "id", "arena", "y"}
    assert "arena__1" not in merged.possible


def test_a_cross_join_consumer_numbers_a_summary_key_possible_on_both_sides() -> None:
    first = _columns_of("frame", "id", "x", possible={"arena"})
    second = _columns_of("frame", "y", possible={"arena"})

    merged = merged_input([first, second], cross_join=True)

    assert {"arena", "arena__1"} <= merged.possible


def test_a_summary_key_that_neither_side_may_have_is_not_numbered() -> None:
    merged = merged_input(
        [_columns_of("frame", "id", "x"), _columns_of("frame", "y", "arena")]
    )

    assert merged.guaranteed == {"frame", "id", "x", "y", "arena"}
    assert "arena__1" not in merged.possible


def test_the_merged_columns_equal_the_runs_for_two_binned_summaries(
    tmp_path: Path,
) -> None:
    """``individual-aggregate`` beside ``sequence-aggregate`` joins on the bins."""
    columns = _outputs(
        _binned("per_id", "individual-aggregate"),
        _binned("collective", "sequence-aggregate"),
    )
    per_id, collective = columns["per_id"], columns["collective"]

    merged = merged_input([per_id, collective])

    assert merged.guaranteed == _run_columns(
        tmp_path, per_id.guaranteed, collective.guaranteed
    )
    assert {"bin_start", "bin_end"} <= merged.guaranteed
    assert not {"bin_start__1", "bin_end__1"} & merged.possible


def _frame_aggregate(tracks: ColumnSet) -> ColumnSet:
    declared = declaration_catalog().get("frame-aggregate")
    assert declared is not None
    values: dict[str, JsonValue] = {
        **declared.param_defaults,
        "columns": ["X"],
        "aggs": ["mean"],
    }
    return output_columns(declared.provides, tracks, values)


_TRACK_TABLE = frozenset({"frame", "time", "id", "group", "sequence", "X", "Y"})


def test_the_merged_columns_equal_the_runs_for_tracks_with_an_arena(
    tmp_path: Path,
) -> None:
    """Every table has ``arena``, and ``frame-aggregate`` keeps it from its input."""
    tracks = measured_columns([_TRACK_TABLE | {"arena"}, _TRACK_TABLE | {"arena"}])
    assert tracks is not None
    summary = _frame_aggregate(tracks)

    merged = merged_input([tracks, summary])

    assert "arena" in tracks.guaranteed
    assert "arena" in summary.guaranteed
    assert merged.guaranteed == _run_columns(
        tmp_path, tracks.guaranteed, summary.guaranteed
    )
    assert "arena__1" not in merged.possible


def test_the_possible_columns_hold_the_runs_over_tables_where_some_have_an_arena(
    tmp_path: Path,
) -> None:
    with_arena = _TRACK_TABLE | {"arena"}
    tracks = measured_columns([with_arena, _TRACK_TABLE])
    assert tracks is not None
    summary = _frame_aggregate(tracks)

    merged = merged_input([tracks, summary])

    assert "arena" not in merged.guaranteed
    assert _run_columns(tmp_path, with_arena, summary.possible) <= merged.possible
    assert _run_columns(tmp_path, _TRACK_TABLE, summary.guaranteed) <= merged.possible


def test_the_tracks_of_a_recipe_may_hold_an_arena_that_no_table_guarantees() -> None:
    """``assign-arenas`` writes it, and a schema lists it as an optional text column."""
    tracks = tracks_columns(declaration_catalog())

    assert "arena" in tracks.possible
    assert "arena" not in tracks.guaranteed
    assert tracks.admits("arena")
    assert not tracks.admits("bin_start")
    columns = {
        c.column.name
        for c in tracks_provides().conditional
        if isinstance(c.column, Column)
    }
    assert "arena" in columns


@pytest.mark.parametrize("feature", AGGREGATES)
def test_a_subgroup_by_arena_over_the_tracks_is_a_caution_and_not_a_problem(
    feature: str,
) -> None:
    """The tracks may hold an arena that no table guarantees, so the run decides."""
    step: dict[str, JsonValue] = {
        "id": "agg",
        "type": "feature",
        "feature": feature,
        "inputs": [TRACKS_INPUT],
        "params": {"columns": ["X"], "aggs": ["mean"], "subgroup_col": "arena"},
    }

    report = validation_report({"steps": [step]})

    assert report.problems == ()
    assert [(c.step, c.message) for c in report.cautions] == [
        (
            "agg",
            "'arena' may be missing from its merged input. An input may contain it, "
            "and none guarantees it",
        )
    ]


def _arena_summary_recipe(column: str) -> dict[str, JsonValue]:
    """A step that subgroups by *column* over two summaries, which both may hold ``arena``."""
    steps: list[JsonValue] = [
        {
            "id": name,
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": [TRACKS_INPUT],
            "params": {"columns": [source], "aggs": ["mean"]},
        }
        for name, source in (("left", "X"), ("right", "Y"))
    ]
    steps.append(
        {
            "id": "reader",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "left"}, {"step": "right"}],
            "params": {"columns": ["frame"], "aggs": ["mean"], "subgroup_col": column},
        }
    )
    return {"steps": steps}


def test_a_numbered_summary_key_behind_a_merge_that_joins_it_is_a_problem() -> None:
    """The merge joins ``arena`` of both tables, so ``arena__1`` is never written."""
    report = validation_report(_arena_summary_recipe("arena__1"))

    assert [problem.step for problem in report.problems] == ["reader"]
    assert "'arena__1'" in report.problems[0].message
    assert "reader" not in [caution.step for caution in report.cautions]


def test_the_summary_key_behind_the_same_merge_is_a_caution() -> None:
    report = validation_report(_arena_summary_recipe("arena"))

    assert report.problems == ()
    assert "reader" in [caution.step for caution in report.cautions]


# --- the join check over a recipe --------------------------------------------


def _reads(
    step_id: str, feature: str, inputs: list[JsonValue], **params: JsonValue
) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": inputs,
        "params": dict(params),
    }


def _speed_summary(
    step_id: str, feature: str, **params: JsonValue
) -> dict[str, JsonValue]:
    return _reads(
        step_id,
        feature,
        [{"step": "speed"}],
        columns=["speed"],
        aggs=["mean"],
        **params,
    )


def _join_problems(report_problems: tuple[Problem, ...]) -> list[Problem]:
    return [problem for problem in report_problems if "cannot read" in problem.message]


def test_a_binned_summary_beside_the_rows_it_cannot_describe_is_refused_at_the_step() -> (
    None
):
    steps = [
        _SPEED,
        _speed_summary("seq", "sequence-aggregate", bin_s=10),
        _reads(
            "join",
            "individual-aggregate",
            [{"step": "speed"}, {"step": "seq"}],
            columns=["speed"],
            aggs=["mean"],
        ),
    ]
    expected = (
        "join cannot read seq beside speed: seq's output names nobody and has "
        "bin_start, which speed cannot have"
    )

    report = validation_report({"steps": steps})

    assert _join_problems(report.problems) == [Problem("join", "inputs", expected)]
    assert not report.valid


def test_a_binned_summary_beside_the_tracks_is_refused_and_an_arena_summary_is_not() -> (
    None
):
    binned = _reads(
        "seq",
        "sequence-aggregate",
        [TRACKS_INPUT],
        columns=["X"],
        aggs=["mean"],
        bin_s=10,
    )
    arenas = _reads("arenas", "track-coverage", [TRACKS_INPUT])

    def join(summary: str) -> dict[str, JsonValue]:
        return _reads(
            "join",
            "individual-aggregate",
            [TRACKS_INPUT, {"step": summary}],
            columns=["X"],
            aggs=["mean"],
        )

    refused = validation_report({"steps": [binned, join("seq")]})
    plain = validation_report({"steps": [arenas, join("arenas")]})

    assert [p.message for p in _join_problems(refused.problems)] == [
        "join cannot read seq beside tracks: seq's output names nobody and has "
        "bin_start, which tracks cannot have"
    ]
    assert _join_problems(plain.problems) == []


def test_two_binned_summaries_plan_clean_and_join_on_their_bins() -> None:
    steps = [
        _SPEED,
        _speed_summary("per_id", "individual-aggregate", bin_s=10),
        _speed_summary("collective", "sequence-aggregate", bin_s=10),
        _reads(
            "join",
            "individual-aggregate",
            [{"step": "per_id"}, {"step": "collective"}],
            columns=["speed_mean"],
            aggs=["mean"],
        ),
    ]

    report = validation_report({"steps": steps})

    assert report.problems == ()


def test_a_summary_with_a_subgroup_column_joined_by_the_entry_is_cautioned() -> None:
    """The run refuses it unless the other side has one row, so the plan only warns."""
    steps = [
        _SPEED,
        _speed_summary("seq", "sequence-aggregate", subgroup_col="vx"),
        _reads(
            "join",
            "individual-aggregate",
            [{"step": "speed"}, {"step": "seq"}],
            columns=["speed"],
            aggs=["mean"],
        ),
    ]
    expected = (
        "join reads seq beside speed by the entry, and seq sets subgroup_col to vx, "
        "with one row per subgroup. The run refuses the join where both have more "
        "than one row. A subgroup does not join"
    )

    report = validation_report({"steps": steps})

    assert Problem("join", "inputs", expected) in report.cautions
    assert report.problems == ()


def test_a_summary_without_a_subgroup_joins_by_the_entry_without_a_problem() -> None:
    steps = [
        _SPEED,
        _speed_summary("seq", "sequence-aggregate"),
        _reads(
            "join",
            "individual-aggregate",
            [{"step": "speed"}, {"step": "seq"}],
            columns=["speed"],
            aggs=["mean"],
        ),
    ]

    assert _join_problems(validation_report({"steps": steps}).problems) == []


def test_an_as_input_step_that_reads_a_collective_first_is_cautioned() -> None:
    steps = [
        _SPEED,
        _speed_summary("seq", "sequence-aggregate"),
        _reads("stack", "temporal-stack", [{"step": "seq"}, {"step": "speed"}]),
    ]
    expected = (
        "stack emits as-input and takes its level from input 0, seq, which names "
        "nobody. Put the input with the finest rows first"
    )

    report = validation_report({"steps": steps})

    assert Problem("stack", "inputs", expected) in report.cautions
    assert _join_problems(report.problems) == []


def test_an_insert_that_would_leave_a_child_unable_to_join_is_refused_by_name() -> None:
    """``frame-aggregate``, declared as rows of individuals without bins, in place of ``per_id``."""
    steps = [
        _SPEED,
        _speed_summary("per_id", "individual-aggregate", bin_s=10),
        _speed_summary("collective", "sequence-aggregate", bin_s=10),
        _reads(
            "join",
            "individual-aggregate",
            [{"step": "per_id"}, {"step": "collective"}],
            columns=["speed_mean"],
            aggs=["mean"],
        ),
    ]
    entries = dict(declaration_catalog().entries)
    entries["frame-aggregate"] = replace(
        entries["frame-aggregate"],
        provides=Provides(
            adds=(Column("group"), Column("sequence"), Column("id"), Column("speed"))
        ),
    )
    catalog = DeclarationCatalog(entries=entries)

    report = insert_candidates(read_recipe({"steps": steps}), "per_id", catalog)

    refusal = report.candidates["frame-aggregate"]
    assert not refusal.allowed
    assert refusal.reason == (
        "join cannot read collective beside frame-aggregate: collective's output "
        "names nobody and has bin_start, which frame-aggregate cannot have"
    )


# --- pair keys that label-statistics may write --------------------------------


_PAIR_KEY_COLUMNS = frozenset({"id1", "id2", "perspective"})

_PAIR_WORLD: dict[str, JsonValue] = {
    "id": "pairs",
    "type": "feature",
    "feature": "pair-egocentric",
    "params": {"pose": {"pose_n": 3}, "neck_idx": 0, "tail_base_idx": 1},
}


def _statistics_step(
    step_id: str, source: str, column: str, **params: JsonValue
) -> dict[str, JsonValue]:
    """A ``label-statistics`` step over *column* of *source*."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": source}],
        "params": {"labels": {"column": column}, "states": [0, 1], **params},
    }


def _reads_id1(source: str) -> dict[str, JsonValue]:
    """A summary of the statistics of *source* that subgroups by ``id1``."""
    return {
        "id": "reader",
        "type": "feature",
        "feature": "sequence-aggregate",
        "inputs": [{"step": source}],
        "params": {"columns": ["coverage"], "aggs": ["mean"], "subgroup_col": "id1"},
    }


_ID1_CAUTION = (
    "'id1' may be missing from its merged input. An input may contain it, and none "
    "guarantees it"
)


@pytest.mark.parametrize(
    "steps",
    [
        [_PAIR_WORLD, _statistics_step("stats", "pairs", "frame")],
        [_SPEED, _statistics_step("stats", "speed", "vx")],
    ],
    ids=["pairs", "individuals"],
)
def test_a_step_reading_id1_below_label_statistics_is_valid_with_a_caution(
    steps: list[dict[str, JsonValue]],
) -> None:
    recipe: dict[str, JsonValue] = {"steps": [*steps, _reads_id1("stats")]}

    report = validation_report(recipe)
    stats = resolved_columns(Recipe.model_validate(recipe))["stats"]

    assert report.problems == ()
    assert [(c.step, c.message) for c in report.cautions if c.step == "reader"] == [
        ("reader", _ID1_CAUTION)
    ]
    assert _PAIR_KEY_COLUMNS <= stats.possible
    assert not _PAIR_KEY_COLUMNS & stats.guaranteed


# --- subgroup statistics have no pair key --------------------------------------


def _subgroup_statistics(column: str = "arena") -> list[dict[str, JsonValue]]:
    """A per-frame aggregate subgrouped by *column*, and its label statistics."""
    return [
        {
            "id": "frames",
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": [TRACKS_INPUT],
            "params": {"columns": ["X"], "aggs": ["mean"], "subgroup_col": column},
        },
        _statistics_step("stats", "frames", "X_mean", subgroup_col=column),
    ]


def _joins(*inputs: str) -> dict[str, JsonValue]:
    return {
        "id": "join",
        "type": "feature",
        "feature": "individual-aggregate",
        "inputs": [{"step": name} for name in inputs],
        "params": {"columns": ["speed"], "aggs": ["mean"]},
    }


_ARENA_REFUSAL = (
    "join cannot read stats beside speed: stats's output names nobody and has "
    "arena, which speed cannot have"
)


def test_subgroup_statistics_cannot_be_joined_beside_rows_without_their_key() -> None:
    steps = [_SPEED, *_subgroup_statistics(), _joins("speed", "stats")]

    report = validation_report({"steps": steps})

    assert [p.message for p in report.problems if p.step == "join"] == [_ARENA_REFUSAL]


def test_a_copy_of_subgroup_statistics_has_no_pair_key_either() -> None:
    tagged: dict[str, JsonValue] = {
        "id": "tagged",
        "type": "feature",
        "feature": "sequence-tag-columns",
        "inputs": [{"step": "stats"}],
        "params": {"fields": ["condition"]},
    }
    steps = [_SPEED, *_subgroup_statistics(), tagged, _joins("speed", "tagged")]

    report = validation_report({"steps": steps})

    assert [p.message for p in report.problems if p.step == "join"] == [
        _ARENA_REFUSAL.replace("stats", "tagged")
    ]


def test_an_insert_below_a_step_beside_subgroup_statistics_is_refused() -> None:
    """``sequence-aggregate``, declared as rows of individuals without an arena."""
    steps = [
        *_subgroup_statistics(),
        {
            "id": "first",
            "type": "feature",
            "feature": "individual-aggregate",
            "inputs": [TRACKS_INPUT],
            "params": {"columns": ["X"], "aggs": ["mean"], "subgroup_col": "arena"},
        },
        {
            "id": "join",
            "type": "feature",
            "feature": "individual-aggregate",
            "inputs": [{"step": "first"}, {"step": "stats"}],
            "params": {"columns": ["X_mean"], "aggs": ["mean"]},
        },
    ]
    entries = dict(declaration_catalog().entries)
    entries["sequence-aggregate"] = replace(
        entries["sequence-aggregate"],
        provides=Provides(
            adds=(Column("group"), Column("sequence"), Column("id"), Column("X_mean"))
        ),
    )

    report = insert_candidates(
        read_recipe({"steps": steps}), "first", DeclarationCatalog(entries=entries)
    )

    refusal = report.candidates["sequence-aggregate"]
    assert not refusal.allowed
    assert refusal.reason == (
        "join cannot read stats beside sequence-aggregate: stats's output names "
        "nobody and has arena, which sequence-aggregate cannot have"
    )


def _subgroup_text_of(producer: str) -> str:
    return (
        f"{producer} sets subgroup_col to vx, with one row per subgroup. The run "
        "refuses the join where both have more than one row. A subgroup does not join"
    )


def _by_speed(step_id: str) -> list[dict[str, JsonValue]]:
    """Statistics subgrouped by ``vx``, over a per-frame aggregate of speed."""
    frames = f"{step_id}_frames"
    return [
        {
            "id": frames,
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": [{"step": "speed"}],
            "params": {"columns": ["speed"], "aggs": ["mean"], "subgroup_col": "vx"},
        },
        _statistics_step(step_id, frames, "speed_mean", subgroup_col="vx"),
    ]


@pytest.mark.parametrize(
    ("others", "beside", "texts"),
    [
        (
            [],
            "speed",
            ["join reads stats beside speed by the entry, and "],
        ),
        (
            [_PAIR_WORLD],
            "pairs",
            ["join reads stats beside pairs by the entry, and "],
        ),
        (
            _by_speed("more"),
            "more",
            [
                "join reads stats beside more by the entry, and ",
                "join reads more beside stats by the entry, and ",
            ],
        ),
    ],
    ids=["per-frame-rows", "pair-rows", "subgroup-statistics"],
)
def test_subgroup_statistics_joined_by_the_entry_are_cautioned(
    others: list[dict[str, JsonValue]], beside: str, texts: list[str]
) -> None:
    steps = [_SPEED, *_by_speed("stats"), *others, _joins("stats", beside)]

    report = validation_report({"steps": steps})

    cautions = [
        c.message
        for c in report.cautions
        if c.step == "join" and "subgroup" in c.message
    ]
    producers = ["stats", "more"]
    assert cautions == [
        head + _subgroup_text_of(producer) for head, producer in zip(texts, producers)
    ]


def test_pair_statistics_first_are_said_to_may_name_nobody() -> None:
    """A step that takes its level from input 0 and reads pair statistics there."""
    columns = resolved_columns(
        Recipe.model_validate(
            {"steps": [_PAIR_WORLD, _statistics_step("stats", "pairs", "frame")]}
        )
    )["stats"]
    speed = resolved_columns(Recipe.model_validate({"steps": [_SPEED]}))["speed"]
    consumer = declaration_catalog().entries["temporal-stack"]

    caution = level_caution(
        "stack", [JoinInput("stats", columns), JoinInput("speed", speed)], consumer
    )

    assert caution == (
        "stack emits as-input and takes its level from input 0, stats, which may "
        "name nobody. Put the input with the finest rows first"
    )


def test_statistics_beside_a_binned_summary_and_individuals_are_left_to_the_run() -> (
    None
):
    """The run refuses this join, as
    ``test_the_statistics_and_a_binned_summary_beside_individuals_are_refused``
    in ``test_multi_input_alignment.py`` asserts. The statistics may name a pair,
    so the plan says nothing."""
    steps = [
        _SPEED,
        {
            "id": "group",
            "type": "feature",
            "feature": "collective-motion-metrics",
            "inputs": [TRACKS_INPUT],
        },
        _statistics_step("stats", "group", "polarization"),
        {
            "id": "bins",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "speed"}],
            "params": {"columns": ["speed"], "aggs": ["mean"], "bin_s": 10},
        },
        _joins("stats", "bins", "speed"),
    ]

    report = validation_report({"steps": steps})

    assert [p for p in report.problems if p.step == "join"] == []
    assert [c for c in report.cautions if c.step == "join"] == []


def test_a_guaranteed_pair_key_beside_a_subgroup_column_is_recorded() -> None:
    steps = [
        _PAIR_WORLD,
        {
            "id": "per_pair",
            "type": "feature",
            "feature": "sequence-aggregate",
            "inputs": [{"step": "pairs"}],
            "params": {"columns": ["frame"], "aggs": ["mean"], "subgroup_col": "id1"},
        },
    ]

    columns = resolved_columns(Recipe.model_validate({"steps": steps}))["per_pair"]

    assert "id1" in columns.guaranteed
    assert "id1" in columns.possible


_PAIR_KEY_DEFINITION: str = (
    MINIMAL_SOURCE.replace(
        "        scale: float = 1.0\n",
        "        scale: float = 1.0\n        subgroup_col: str | None = None\n",
    )
    .replace(
        "    consumed_roots = ()\n",
        "    consumed_roots = ()\n"
        '    requires = (ParamColumn("subgroup_col"),)\n'
        "    provides = Provides(\n"
        "        conditional=(\n"
        '            Conditional(Column("id1")),\n'
        '            Conditional(ParamColumn("subgroup_col"), when_param="subgroup_col"),\n'
        "        )\n"
        "    )\n",
    )
    .replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.core.params import Params as ParamsBase\n"
        "from mosaic.core.pipeline.column_contract import (\n"
        "    Column,\n    Conditional,\n    ParamColumn,\n    Provides,\n)\n",
    )
)
"""A definition with a ``subgroup_col`` that may write ``id1``."""


def test_a_definition_s_columns_are_recorded_as_it_declares_them(
    tmp_path: Path,
) -> None:
    """No check holds a definition to the rule on ``subgroup_col`` and pair keys."""
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: _PAIR_KEY_DEFINITION})
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "defined",
                    "type": "feature",
                    "feature": f"def:{MINIMAL_NAME}",
                    "inputs": [TRACKS_INPUT],
                    "params": {"subgroup_col": "arena"},
                }
            ]
        }
    )

    with definition_scope(dataset, load=False):
        columns = resolved_columns(recipe)["defined"]

    assert "id1" in columns.possible - columns.guaranteed
