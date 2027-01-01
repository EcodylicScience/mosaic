"""A recipe that names every camera variant of a step in one reference.

``{"step": "trex", "cameras": "all"}`` at a params field typed ``CameraViews``
reads the variant or the run of each camera of the step. A recipe is checked
here without a dataset, where no step is expanded per camera.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping

import pytest
from pydantic import ValidationError

from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline.graph import (
    Problem,
    Recipe,
    RecipeInvalid,
    check_recipe,
    editor_catalog,
    params_reference_site,
    read_recipe,
    step_type_detail,
)
from mosaic.core.pipeline.graph.digest import recipe_digest
from mosaic.core.pipeline.graph.resolve import (
    ResolvedStep,
    build_step_feature,
    build_step_op_params,
    resolve_step_spec,
    run_reference_fields,
)
from mosaic.core.pipeline.types import CameraViews, Result
from mosaic.core.pipeline.types.views import STAND_IN_CAMERAS, is_stand_in
from tests.helpers import (
    VIEWS_FEATURE,
    VIEWS_OP,
    ViewsFeature,
    ViewsParams,
    registered_features,
    registered_views_steps,
    views_step,
)

type Document = dict[str, object]

_TREX: Document = {
    "id": "trex",
    "type": "op",
    "kind": "trex",
    "params": {
        "detect_type": "background_subtraction",
        "track_max_individuals": 4,
        "cm_per_pixel": 0.05,
    },
}
_SPEED: Document = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
    "tracks": {"step": "trex"},
}


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    with registered_views_steps():
        yield


def _recipe(*steps: Mapping[str, object]) -> Recipe:
    return Recipe.model_validate({"steps": list(steps)})


def _problems(*steps: Mapping[str, object]) -> tuple[Problem, ...]:
    return check_recipe(_recipe(*steps))


def _the_problem(where: str, *steps: Mapping[str, object]) -> Problem:
    found = _problems(*steps)
    assert [problem.where for problem in found] == [where], found
    return found[0]


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
@pytest.mark.parametrize("cameras", ["all", ["a", "b"]], ids=["every-camera", "listed"])
@pytest.mark.parametrize("referenced", ["trex", "speed"])
def test_a_views_reference_validates(
    op: bool, cameras: JsonValue, referenced: str
) -> None:
    views: dict[str, JsonValue] = {"step": referenced, "cameras": cameras}

    assert _problems(_TREX, _SPEED, views_step(views, op=op)) == ()


def test_the_written_order_of_the_cameras_carries_no_meaning() -> None:
    written: tuple[list[JsonValue], ...] = (["b", "a"], ["a", "b"])
    first, second = (
        _recipe(_TREX, views_step({"step": "trex", "cameras": cameras}))
        for cameras in written
    )

    assert recipe_digest(first) == recipe_digest(second)
    assert first.step("lined").model_dump() == second.step("lined").model_dump()


@pytest.mark.parametrize(
    ("cameras", "message"),
    [
        pytest.param([], "names no camera", id="empty"),
        pytest.param(["b", "a", "b"], "more than once", id="repeated"),
        pytest.param(["b", 1], "cameras", id="number"),
    ],
)
def test_a_camera_list_that_names_no_cameras_is_refused_at_parse(
    cameras: JsonValue, message: str
) -> None:
    views: dict[str, JsonValue] = {"step": "trex", "cameras": cameras}

    with pytest.raises(ValidationError, match=message) as refused:
        _ = _recipe(_TREX, views_step(views))

    assert "Extra inputs" not in str(refused.value)


@pytest.mark.parametrize(
    ("step", "where"),
    [
        pytest.param(
            {**_SPEED, "tracks": {"step": "trex", "cameras": "all"}},
            "tracks.cameras",
            id="tracks",
        ),
        pytest.param(
            {
                "id": "stacked",
                "type": "feature",
                "feature": "temporal-stack",
                "inputs": [{"step": "speed", "cameras": "all"}],
            },
            "inputs[0]",
            id="inputs",
        ),
    ],
)
def test_a_step_reference_takes_no_cameras(step: Document, where: str) -> None:
    steps = [_TREX, step] if step["id"] == "speed" else [_TREX, _SPEED, step]

    with pytest.raises(RecipeInvalid) as refused:
        _ = read_recipe({"steps": steps})

    assert any(problem.where.startswith(where) for problem in refused.value.problems)


_LABELS: Document = {
    "id": "labels",
    "type": "op",
    "kind": "convert-labels",
    "params": {"source_format": "calms21_npy"},
}
_TEMPLATES: Document = {
    "id": "templates",
    "type": "feature",
    "feature": "extract-templates",
    "inputs": [{"step": "speed"}],
    "params": {"n_templates": 8},
}


@pytest.mark.parametrize(
    ("steps", "where"),
    [
        pytest.param(
            (
                _LABELS,
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {
                        "labels": {"step": "labels", "cameras": "all"},
                        "n_total": 10,
                    },
                },
            ),
            "params.labels",
            id="labels",
        ),
        pytest.param(
            (
                _TEMPLATES,
                {
                    "id": "tsne",
                    "type": "feature",
                    "feature": "global-tsne",
                    "inputs": [{"step": "speed"}],
                    "params": {
                        "templates": {
                            "step": "templates",
                            "pattern": "templates.parquet",
                            "cameras": "all",
                        }
                    },
                },
            ),
            "params.templates",
            id="run",
        ),
    ],
)
def test_cameras_at_a_field_of_one_value_are_a_problem(
    steps: tuple[Document, ...], where: str
) -> None:
    problem = _the_problem(where, _TREX, _SPEED, *steps)

    assert "takes no cameras" in problem.message


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_views_reference_without_cameras_is_a_problem(op: bool) -> None:
    problem = _the_problem("params.views", _TREX, views_step({"step": "trex"}, op=op))

    assert '"cameras": "all"' in problem.message


def test_a_reference_at_a_plain_field_names_camera_views_among_the_sites() -> None:
    speed = {**_SPEED, "params": {"step_size": {"step": "trex"}}}

    problem = _the_problem("params.step_size", _TREX, speed)

    assert "CameraViews" in problem.message


@pytest.mark.parametrize(
    ("referenced", "writes"),
    [
        pytest.param(
            {
                "id": "other",
                "type": "op",
                "kind": "transcode",
                "params": {"target": "analysis"},
            },
            "writes media",
            id="media",
        ),
        pytest.param({**_LABELS, "id": "other"}, "writes labels", id="labels"),
        pytest.param(
            {
                "id": "other",
                "type": "op",
                "kind": "train-pose",
                "params": {"data": {"name": "set"}},
            },
            "writes a model",
            id="model",
        ),
    ],
)
def test_a_views_reference_names_a_step_that_has_views(
    referenced: Document, writes: str
) -> None:
    views: dict[str, JsonValue] = {"step": "other", "cameras": "all"}

    found = [
        problem
        for problem in _problems(referenced, views_step(views))
        if problem.step == "lined"
    ]

    assert [problem.where for problem in found] == ["params.views"], found
    assert writes in found[0].message


def test_a_views_reference_takes_no_pattern() -> None:
    views: dict[str, JsonValue] = {
        "step": "trex",
        "cameras": "all",
        "pattern": "*.parquet",
    }

    problem = _the_problem("params.views", _TREX, views_step(views))

    assert "takes no pattern" in problem.message


@pytest.mark.parametrize(
    "unpinned", [{}, {"run_id": None}, {"run_id": ""}], ids=["omitted", "null", "empty"]
)
def test_a_literal_run_of_each_camera_names_its_run(
    unpinned: dict[str, str | None],
) -> None:
    views: dict[str, JsonValue] = {
        "a": {"feature": "speed-angvel__from__tracks", "run_id": "0.1-aaaaaaaaaa"},
        "b": {"feature": "speed-angvel__from__tracks", **unpinned},
    }

    problem = _the_problem("params.views", views_step(views))

    assert "camera 'b'" in problem.message


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_a_views_reference_of_one_camera_is_a_problem(op: bool) -> None:
    views: dict[str, JsonValue] = {"step": "trex", "cameras": ["b"]}

    problem = _the_problem("params.views", _TREX, views_step(views, op=op))

    assert "at least two cameras" in problem.message


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
@pytest.mark.parametrize(
    "first",
    [
        pytest.param("v1", id="variant"),
        pytest.param(5, id="number"),
        pytest.param(None, id="null"),
        pytest.param({"feature": 1}, id="bad-run"),
        pytest.param({"step": "q"}, id="reference"),
        pytest.param({"feature": "speed", "run_id": "r", "x": 1}, id="extra-key"),
    ],
)
@pytest.mark.parametrize("second", ["v2", 5], ids=["then-variant", "then-number"])
def test_a_written_mapping_with_the_stand_in_keys_is_checked(
    op: bool, first: JsonValue, second: JsonValue
) -> None:
    views: dict[str, JsonValue] = dict(
        zip(STAND_IN_CAMERAS, (first, second), strict=True)
    )

    found = _problems(views_step(views, op=op))

    assert found
    assert all(problem.where.startswith("params.views") for problem in found), found


def test_the_stand_in_keys_at_a_field_without_views_are_an_ordinary_problem() -> None:
    values = dict.fromkeys(STAND_IN_CAMERAS, 5)
    speed = {**_SPEED, "params": {"step_size": values}}

    found = _problems(_TREX, speed)

    assert found
    assert all(problem.where.startswith("params.step_size") for problem in found), found


def test_a_literal_variant_of_each_camera_validates() -> None:
    views: dict[str, JsonValue] = {
        "a": "convert-x.0.1-aaaaaaaaaa",
        "b": "convert-x.0.1-bbbbbbbbbb",
    }

    assert _problems(views_step(views)) == ()


@pytest.mark.parametrize("name", [VIEWS_FEATURE, VIEWS_OP])
def test_the_catalog_lists_a_views_field(name: str) -> None:
    entries = {entry.name: entry for entry in editor_catalog().entries}

    assert entries[name].reference_fields == {"views": "views"}

    [row] = step_type_detail(name).params
    assert row.path == "views"
    assert row.type == '{"step": "<id>", "cameras": "all" | ["<camera>", ...]}'
    assert row.reference == "views"


class _OptionalViewsParams(Params):
    views: CameraViews | None = None


class _OptionalViewsFeature(ViewsFeature):
    name = "views-probe-optional"
    Params = _OptionalViewsParams


def test_an_optional_views_field_is_a_views_site() -> None:
    with registered_features(_OptionalViewsFeature):
        site = params_reference_site("feature", _OptionalViewsFeature.name, "views")

    assert site == "views"


def test_a_views_field_can_name_a_run() -> None:
    """A cleanup reads a step with unknown params as reading every run."""
    assert run_reference_fields(VIEWS_FEATURE) == {"views"}


def _resolved_tracks(step_id: str, variant: str) -> ResolvedStep:
    return ResolvedStep(step_id=step_id, run_id=variant, tracks_variant=variant)


def _resolved_run(step_id: str, run_id: str) -> ResolvedStep:
    return ResolvedStep(step_id=step_id, storage_name="speed", run_id=run_id)


@pytest.mark.parametrize("op", [False, True], ids=["feature", "op"])
def test_every_camera_of_a_document_is_a_stand_in(op: bool) -> None:
    recipe = _recipe(_TREX, views_step({"step": "trex", "cameras": "all"}, op=op))
    resolved = {"trex": _resolved_tracks("trex", "trex.4-0000000000")}

    spec = resolve_step_spec(recipe, "lined", resolved)
    params = (
        build_step_op_params(spec, stand_ins=("views",))
        if op
        else build_step_feature(spec, stand_ins=("views",)).params
    )

    assert isinstance(params, ViewsParams)
    assert is_stand_in(params.views)
    assert [view for _, view in params.views.ordered()] == ["trex.4-0000000000"] * 2
    with pytest.raises(ValidationError, match="forward slash"):
        _ = CameraViews.model_validate(params.views.model_dump())


def test_a_stand_in_over_runs_holds_the_run_of_the_step() -> None:
    recipe = _recipe(_TREX, _SPEED, views_step({"step": "speed", "cameras": "all"}))
    resolved = {"speed": _resolved_run("speed", "0.1-cccccccccc")}

    params = build_step_feature(
        resolve_step_spec(recipe, "lined", resolved), stand_ins=("views",)
    ).params

    assert isinstance(params, ViewsParams)
    assert is_stand_in(params.views)
    run = Result(feature="speed", run_id="0.1-cccccccccc")
    assert [view for _, view in params.views.ordered()] == [run, run]


def test_a_mapping_of_cameras_is_no_stand_in() -> None:
    assert not is_stand_in(CameraViews({"a": "v1", "b": "v2"}))


@pytest.mark.parametrize("referenced", ["trex", "speed"])
def test_each_camera_reads_its_own_step_where_the_step_is_expanded(
    referenced: str,
) -> None:
    ids = [referenced, f"{referenced}@a", f"{referenced}@b"]
    expanded: list[Document] = [
        {**(_TREX if referenced == "trex" else _SPEED), "id": step_id}
        for step_id in ids
    ]
    views: dict[str, JsonValue] = {"step": f"{referenced}@a", "cameras": ["a", "b"]}
    steps = (
        [*expanded, views_step(views)]
        if referenced == "trex"
        else [_TREX, *expanded, views_step(views)]
    )
    resolve = _resolved_tracks if referenced == "trex" else _resolved_run
    resolved = {step_id: resolve(step_id, f"v-{step_id}") for step_id in ids}

    spec = resolve_step_spec(_recipe(*steps), "lined", resolved)
    del resolved[f"{referenced}@b"]
    unresolved = resolve_step_spec(_recipe(*steps), "lined", resolved)

    # A camera whose own step has no identity does not read the bare step's.
    assert unresolved.params["views"] == views
    if referenced == "trex":
        assert spec.params["views"] == {"a": "v-trex@a", "b": "v-trex@b"}
    else:
        assert spec.params["views"] == {
            camera: {"feature": "speed", "run_id": f"v-speed@{camera}"}
            for camera in ("a", "b")
        }
