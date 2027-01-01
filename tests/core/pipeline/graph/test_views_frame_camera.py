"""The camera on whose frames a run over views wrote its rows.

A feature that names a ``reference_camera`` writes the rows of that camera. A run
records it, and a step may join those rows with the tables of that camera and of
no other. :class:`~tests.helpers.ViewsFeature` names none, and its rows keep a
frame axis of their own.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pytest

from mosaic.behavior.feature_library.align_views import AlignViews
from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import BoundRef, Plan, Recipe, plan_pipeline
from mosaic.core.pipeline.index import DriftReads, SuppliedCameras, feature_run_root
from mosaic.core.pipeline.ops import OPS, IdentityDeferred
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    SPEED_OF_TREX_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    FramedViewsFeature,
    FramedViewsParams,
    StackedViewsBelow,
    ViewsBelow,
    ViewsFeature,
    dataset_of_cameras,
    declare_source,
    lose_feature_row,
    problem_places,
    recipe_of,
    registered_features,
    speed_references,
    views_step,
    trex_step_variant,
)

register_ops()

S1: Final = ("g", "s1")
S3: Final = ("g", "s3")
CAMERAS_MIXED: Final = "joins rows of several cameras"
AXES: Final = "joins rows on different frame axes"

Form = Literal[
    "reference", "literal-runs", "literal-variants", "bound-runs", "bound-variants"
]
FORMS: Final[tuple[Form, ...]] = (
    "reference",
    "literal-runs",
    "literal-variants",
    "bound-runs",
    "bound-variants",
)
Over = Literal["literal-runs", "literal-variants"]
OVER: Final[tuple[Over, ...]] = ("literal-runs", "literal-variants")


@dataclass(frozen=True)
class _Framed:
    """Two-camera entries with tracks and a speed run for each camera."""

    ds: Dataset
    variants: Mapping[str, str]
    runs: Mapping[str, Mapping[str, str]]

    def mapping(self, form: Form) -> dict[str, JsonValue]:
        if form == "reference":
            return {"step": "speed-angvel", "cameras": "all"}
        if form.endswith("variants"):
            return dict[str, JsonValue](self.variants)
        return {camera: dict(run) for camera, run in self.runs.items()}

    def views_run(self, form: Form, reference: str = "a", note: str = "") -> Result:
        params: dict[str, object] = {
            "views": self.mapping(form),
            "reference_camera": reference,
            "note": note,
        }
        return run_feature(self.ds, FramedViewsFeature(params=params))

    def below(self, *sources: Result) -> Result:
        return run_feature(self.ds, ViewsBelow(ViewsBelow.Inputs(sources)))


@pytest.fixture
def framed(tmp_path: Path) -> Iterator[_Framed]:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    variants = {camera: trex_step_variant(ds, S1, S3, camera=camera) for camera in "ab"}
    with registered_features(ViewsFeature, FramedViewsFeature, ViewsBelow):
        yield _Framed(ds, variants, speed_references(ds, variants))


def _bound(result: Result) -> BoundRef:
    assert result.run_id is not None
    return BoundRef(feature=result.feature, run_id=result.run_id)


def _result(run: Mapping[str, str]) -> Result:
    return Result(feature=run["feature"], run_id=run["run_id"])


def _reference(result: Result) -> dict[str, str]:
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def _views_step(
    step_id: str, views: Mapping[str, JsonValue], reference: str = "a"
) -> dict[str, JsonValue]:
    """A :class:`FramedViewsFeature` step over *views* in the frame of *reference*."""
    return views_step(
        dict(views),
        step_id=step_id,
        feature=FramedViewsFeature.name,
        reference_camera=reference,
    )


def _reader(step_id: str, *inputs: str) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [name if name == "tracks" else {"step": name} for name in inputs],
    }


def _recipe(*steps: Mapping[str, JsonValue]) -> Recipe:
    return recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, *steps)


def _binds(framed: _Framed, form: Form, **steps: str) -> dict[str, BoundRef]:
    """For a bound *form*, each step bound to a run on the camera given for it."""
    if not form.startswith("bound"):
        return {}
    # The step "other" has the note of its name, so that its run is its own.
    return {
        step_id: _bound(
            framed.views_run(form, reference, "other" if step_id == "other" else "")
        )
        for step_id, reference in steps.items()
    }


def _assert_other_camera(plan: Plan, *places: tuple[str, str]) -> None:
    assert problem_places(plan) == list(places)
    for problem in plan.problems:
        assert CAMERAS_MIXED in problem.message
        assert "'a'" in problem.message
        assert "'b'" in problem.message


# --- A join with the tables of one camera -----------------------------------------


@pytest.fixture
def clocked(framed: _Framed) -> _Framed:
    """:func:`framed` with a clock for each camera, which ``align-views`` reads."""
    declare_source(
        framed.ds,
        framed.ds.get_root("media_raw"),
        clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": 0.0}},
    )
    assert not framed.ds.build_clocks([S1, S3]).failed
    return framed


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("reference", ["a", "b"])
def test_the_rows_of_align_views_join_the_tables_of_their_camera_alone(
    clocked: _Framed, form: Form, reference: str
) -> None:
    step = _views_step("lined", clocked.mapping(form), reference)
    step["feature"] = AlignViews.name
    params: dict[str, JsonValue] = {
        "views": dict(clocked.mapping(form)),
        "reference_camera": reference,
        "ids": "shared",
    }
    step["params"] = params
    recipe = _recipe(step, _reader("merged", "lined", "speed-angvel"))
    bind: dict[str, BoundRef] = {}
    if form.startswith("bound"):
        feature = AlignViews(params=dict[str, object](params))
        bind = {"lined": _bound(run_feature(clocked.ds, feature))}

    plan = plan_pipeline(clocked.ds, recipe, bind=bind, refuse=False)

    other = "b" if reference == "a" else "a"
    _assert_other_camera(plan, (f"merged@{other}", "inputs[1]"))
    assert plan.row_cameras("lined", S1) == {"a", "b"}
    assert plan.row_cameras(f"merged@{reference}", S1) == {"a", "b"}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("reference", ["a", "b"])
def test_the_rows_of_a_views_step_join_the_tables_of_their_camera_alone(
    framed: _Framed, form: Form, reference: str
) -> None:
    recipe = _recipe(
        _views_step("lined", framed.mapping(form), reference),
        _reader("merged", "lined", "speed-angvel"),
    )

    plan = plan_pipeline(
        framed.ds, recipe, bind=_binds(framed, form, lined=reference), refuse=False
    )

    other = "b" if reference == "a" else "a"
    _assert_other_camera(plan, (f"merged@{other}", "inputs[1]"))
    assert plan.row_cameras("lined", S1) == {"a", "b"}
    assert plan.row_cameras(f"merged@{reference}", S1) == {"a", "b"}


@pytest.mark.parametrize("form", [*FORMS, "bound-below"])
def test_a_step_below_keeps_the_camera_of_the_rows(
    framed: _Framed, form: Form | Literal["bound-below"]
) -> None:
    views_form: Form = "literal-runs" if form == "bound-below" else form
    bind = _binds(framed, views_form, lined="a")
    if form == "bound-below":
        bind = {"below": _bound(framed.below(framed.views_run(views_form)))}
    recipe = _recipe(
        _views_step("lined", framed.mapping(views_form)),
        _reader("below", "lined"),
        _reader("merged", "below", "speed-angvel"),
    )

    plan = plan_pipeline(framed.ds, recipe, bind=bind, refuse=False)

    _assert_other_camera(plan, ("merged@b", "inputs[1]"))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("below", [False, True], ids=["views-steps", "steps-below"])
@pytest.mark.parametrize("second", ["a", "b"])
def test_two_tables_of_views_join_when_they_are_on_one_camera(
    framed: _Framed, form: Form, below: bool, second: str
) -> None:
    mapping = framed.mapping(form)
    other = _views_step("other", mapping, second)
    other["params"] = {"views": mapping, "reference_camera": second, "note": "other"}
    steps = [_views_step("lined", mapping), other]
    if below:
        steps += [_reader("under", "lined"), _reader("beside", "other")]
        merged = _reader("merged", "under", "beside")
    else:
        merged = _reader("merged", "lined", "other")
    bind = _binds(framed, form, lined="a", other=second)

    plan = plan_pipeline(framed.ds, _recipe(*steps, merged), bind=bind, refuse=False)

    if second == "a":
        assert plan.problems == ()
    else:
        _assert_other_camera(plan, ("merged", "inputs[1]"))


@pytest.mark.parametrize("lost", [False, True], ids=["whole", "input-lost"])
@pytest.mark.parametrize("over", OVER)
def test_a_bound_run_that_joined_another_camera_is_of_both(
    framed: _Framed, over: Over, lost: bool
) -> None:
    trackers: list[dict[str, JsonValue]] = [
        {
            **TREX_STEP,
            "id": f"tracker-{camera}",
            "params": {**TREX_STEP_PARAMS, "camera": camera},
        }
        for camera in "ab"
    ]
    speeds: list[dict[str, JsonValue]] = [
        {
            **SPEED_OF_TREX_STEP,
            "id": f"speed-{camera}",
            "tracks": {"step": f"tracker-{camera}"},
        }
        for camera in "ab"
    ]
    views = framed.views_run(over)
    mixed = framed.below(views, _result(framed.runs["b"]))
    if lost:
        lose_feature_row(framed.ds, _reference(views), S1)
    steps = (
        *trackers,
        *speeds,
        _views_step("lined", framed.mapping(over)),
        _reader("mixed", "lined", "speed-b"),
    )
    bind = {"mixed": _bound(mixed)}

    alone = plan_pipeline(
        framed.ds,
        recipe_of(*steps, _reader("reader", "mixed")),
        bind=bind,
        refuse=False,
    )
    joined = plan_pipeline(
        framed.ds,
        recipe_of(*steps, _reader("merged", "mixed", "speed-a")),
        bind=bind,
        refuse=False,
    )

    # By entry: the lost row of ``s1`` still counts as of camera ``a``.
    assert _supplied(framed.ds, mixed).frame_cameras == {S1: {"a", "b"}, S3: {"a", "b"}}
    _assert_other_camera(alone, ("reader", "inputs[0]"))
    assert [problem.step for problem in joined.problems] == ["merged"]
    assert CAMERAS_MIXED in joined.problems[0].message


# --- A tracking step without an identity -------------------------------------------


class _DefaultReferenceParams(FramedViewsParams):
    reference_camera: str = "a"


class _DefaultReferenceViews(FramedViewsFeature):
    """A :class:`FramedViewsFeature` whose camera is ``a`` unless a recipe says."""

    name = "views-probe-default-reference"
    Params = _DefaultReferenceParams


@pytest.mark.parametrize("cameras", ["all", ["a", "b"]], ids=["all", "list"])
@pytest.mark.parametrize("written", [True, False], ids=["written", "default"])
def test_a_views_step_over_a_tracker_without_an_identity_keeps_the_camera(
    framed: _Framed,
    monkeypatch: pytest.MonkeyPatch,
    cameras: str | list[str],
    written: bool,
) -> None:
    def defer(*_args: object, **_kwargs: object) -> None:
        raise IdentityDeferred("trex", "its model is not trained yet")

    monkeypatch.setattr(OPS["trex"], "plan_identity", defer)
    views: dict[str, JsonValue] = {
        "step": "trex",
        "cameras": cameras if isinstance(cameras, str) else [*cameras],
    }
    lined = _views_step("lined", views)
    if not written:
        lined["feature"] = _DefaultReferenceViews.name
        lined["params"] = {"views": views}
    recipe = _recipe(lined, _reader("merged", "lined", "speed-angvel"))

    with registered_features(_DefaultReferenceViews):
        plan = plan_pipeline(framed.ds, recipe, refuse=False)

    _assert_other_camera(plan, ("merged@b", "inputs[1]"))


# --- A run that lost the rows of an input -----------------------------------------


@pytest.mark.parametrize("over", OVER)
def test_a_bound_run_whose_input_lost_its_row_keeps_the_camera(
    framed: _Framed, over: Over
) -> None:
    views = framed.views_run(over)
    below = framed.below(views)
    lose_feature_row(framed.ds, _reference(views), S1)
    recipe = _recipe(
        _views_step("lined", framed.mapping(over)),
        _reader("below", "lined"),
        _reader("merged", "below", "speed-angvel"),
    )

    plan = plan_pipeline(framed.ds, recipe, bind={"below": _bound(below)}, refuse=False)

    _assert_other_camera(plan, ("merged@b", "inputs[1]"))
    assert "g:s1" in plan.problems[0].message


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("camera", ["a", "b"])
def test_a_stacked_run_whose_input_lost_its_row_keeps_the_camera(
    framed: _Framed, over: Over, camera: str
) -> None:
    """``s1`` from a views run on camera ``a``, and ``s3`` from camera ``a``."""
    views: Mapping[str, JsonValue] = dict(framed.variants)
    if over == "literal-runs":
        # Runs over ``s1`` alone, so that no run behind the views run holds ``s3``.
        views = {
            name: dict[str, JsonValue](
                _reference(
                    run_feature(
                        framed.ds,
                        SpeedAngvel(params={"step_size": 2}),
                        tracks_run_id=variant,
                        scope=Scope(entries=[S1]),
                    )
                )
            )
            for name, variant in framed.variants.items()
        }
    lined = run_feature(
        framed.ds,
        FramedViewsFeature(params={"views": views, "reference_camera": "a"}),
        scope=Scope(entries=[S1]),
    )
    single = run_feature(
        framed.ds,
        SpeedAngvel(params={"step_size": 3}),
        tracks_run_id=framed.variants["a"],
        scope=Scope(entries=[S3]),
    )
    sources = tuple(
        Result(feature=run.feature, run_id=run.run_id) for run in (lined, single)
    )
    top = run_feature(framed.ds, StackedViewsBelow(StackedViewsBelow.Inputs(sources)))
    lose_feature_row(framed.ds, _reference(lined), S1)
    recipe = recipe_of(
        _views_step("lined", views),
        {
            "id": "single",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "params": {"step_size": 3},
        },
        {**_reader("top", "lined", "single"), "feature": StackedViewsBelow.name},
        _reader("merged", "top", "tracks"),
    )

    with registered_features(StackedViewsBelow):
        plan = plan_pipeline(
            framed.ds,
            recipe,
            bind={"top": _bound(top)},
            tracks_run_id=framed.variants[camera],
            scope=Scope(entries=[S1]),
            refuse=False,
        )

    if camera == "a":
        assert plan.problems == ()
    else:
        _assert_other_camera(plan, ("merged", "inputs[1]"))


# --- A stacked run that lost rows -------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """A run that a stacked run reads, and the recipe step that writes its storage."""

    run: Result
    step: Mapping[str, JsonValue]


def _views_source(
    framed: _Framed,
    over: Over,
    step_id: str,
    reference: str | None,
    *entries: tuple[str, str],
) -> _Source:
    """A views run over *entries*, of no recorded camera where *reference* is None."""
    params: dict[str, JsonValue] = {"views": framed.mapping(over)}
    feature = ViewsFeature
    if reference is not None:
        params["reference_camera"] = reference
        feature = FramedViewsFeature
    run = run_feature(
        framed.ds,
        feature(params=dict(params)),
        scope=Scope(entries=list(entries)) if entries else None,
    )
    step: dict[str, JsonValue] = {
        **_views_step(step_id, framed.mapping(over)),
        "feature": feature.name,
        "params": params,
    }
    return _Source(run, step)


def _speed_source(framed: _Framed, step_id: str, entry: tuple[str, str]) -> _Source:
    """A speed run over the tracks of camera ``b`` of *entry*."""
    run = run_feature(
        framed.ds,
        SpeedAngvel(params={"step_size": 3}),
        tracks_run_id=framed.variants["b"],
        scope=Scope(entries=[entry]),
    )
    step: dict[str, JsonValue] = {
        "id": step_id,
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "params": {"step_size": 3},
    }
    return _Source(run, step)


def _stack(framed: _Framed, *sources: _Source) -> tuple[Result, Result]:
    """A stacked run over *sources*, and a run below it."""
    runs = tuple(
        Result(feature=source.run.feature, run_id=source.run.run_id)
        for source in sources
    )
    stacked = run_feature(framed.ds, StackedViewsBelow(StackedViewsBelow.Inputs(runs)))
    return stacked, framed.below(stacked)


def _plan_below(
    framed: _Framed,
    sources: tuple[_Source, _Source],
    below: Result,
    entry: tuple[str, str],
    camera: str,
) -> Plan:
    """A plan with *below* bound, read alone and joined with the tracks of *camera*."""
    recipe = recipe_of(
        *(source.step for source in sources),
        {**_reader("top", "one", "two"), "feature": StackedViewsBelow.name},
        _reader("below", "top"),
        _reader("reader", "below"),
        _reader("merged", "below", "tracks"),
    )
    return plan_pipeline(
        framed.ds,
        recipe,
        bind={"below": _bound(below)},
        tracks_run_id=framed.variants[camera],
        scope=Scope(entries=[entry]),
        refuse=False,
    )


Second = Literal["views", "speed"]


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("second", ["views", "speed"])
@pytest.mark.parametrize("lost", [S1, S3], ids=["s1-lost", "s3-lost"])
def test_a_lost_stacked_row_is_of_the_camera_of_the_input_that_holds_it(
    framed: _Framed, over: Over, second: Second, lost: tuple[str, str]
) -> None:
    """``s1`` from a views run on camera ``a``, and ``s3`` from camera ``b``."""
    sources = (
        _views_source(framed, over, "one", "a", S1),
        _views_source(framed, over, "two", "b", S3)
        if second == "views"
        else _speed_source(framed, "two", S3),
    )
    with registered_features(StackedViewsBelow):
        stacked, below = _stack(framed, *sources)
        lose_feature_row(framed.ds, _reference(stacked), lost)
        supplied = _supplied(framed.ds, below)
        own, other = ("a", "b") if lost == S1 else ("b", "a")
        joined = _plan_below(framed, sources, below, lost, own)
        crossed = _plan_below(framed, sources, below, lost, other)

    assert supplied.frame_cameras == {S1: {"a"}, S3: {"b"}}
    assert supplied.over_views == frozenset()
    assert joined.problems == ()
    _assert_other_camera(crossed, ("merged", "inputs[1]"))


@pytest.mark.parametrize("over", OVER)
def test_a_lost_stacked_row_takes_no_camera_of_another_input(
    framed: _Framed, over: Over
) -> None:
    """``s3`` is lost by the stacked run and by the speed run that held it."""
    sources = (
        _views_source(framed, over, "one", "a", S1),
        _speed_source(framed, "two", S3),
    )
    with registered_features(StackedViewsBelow):
        stacked, below = _stack(framed, *sources)
        lose_feature_row(framed.ds, _reference(stacked), S3)
        lose_feature_row(framed.ds, _reference(sources[1].run), S3)
        supplied = _supplied(framed.ds, below)

    assert supplied.frame_cameras == {S1: {"a"}}
    assert S3 in supplied.unknown
    assert supplied.over_views == frozenset()


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize(
    ("holder", "asked"), [(None, "a"), ("a", "b")], ids=["unrecorded", "two-cameras"]
)
@pytest.mark.parametrize("both", [False, True], ids=["input-lost", "stack-lost-too"])
def test_a_lost_stacked_row_of_one_of_two_axes_is_over_views(
    framed: _Framed, over: Over, holder: str | None, asked: str, both: bool
) -> None:
    """Both inputs were asked for ``s1``, and their records differ on its axis."""
    first = _views_source(framed, over, "one", holder, S1)
    second = _views_source(framed, over, "two", asked)
    lose_feature_row(framed.ds, _reference(second.run), S1)
    sources = (first, second)
    with registered_features(StackedViewsBelow):
        stacked, below = _stack(framed, *sources)
        lose_feature_row(framed.ds, _reference(first.run), S1)
        if both:
            lose_feature_row(framed.ds, _reference(stacked), S1)
        supplied = _supplied(framed.ds, below)
        plans = [_plan_below(framed, sources, below, S1, camera) for camera in "ab"]

    assert S1 in supplied.over_views
    if holder is not None:
        # A views run without the record leads on to the runs that it read, whose
        # cameras ``over_views`` leaves no part to.
        assert S1 not in supplied.frame_cameras
    for plan in plans:
        assert problem_places(plan) == [("merged", "inputs[1]")]
        assert AXES in plan.problems[0].message


# --- What the records of a stored run say -----------------------------------------


def _supplied(ds: Dataset, run: Result) -> SuppliedCameras:
    assert run.run_id is not None
    return DriftReads(ds).run_cameras(run.feature, run.run_id)


@pytest.mark.parametrize("over", OVER)
def test_the_records_answer_without_the_feature(framed: _Framed, over: Over) -> None:
    views = framed.views_run(over)
    below = framed.below(views)
    lose_feature_row(framed.ds, _reference(views), S1)

    with_feature = _supplied(framed.ds, below)
    with pytest.MonkeyPatch.context() as context:
        context.delitem(FEATURES, FramedViewsFeature.__name__)
        supplied = _supplied(framed.ds, below)

    assert supplied == with_feature
    assert supplied.over_views == frozenset()
    assert supplied.frame_cameras == {S1: {"a"}, S3: {"a"}}
    assert supplied.named[S3] == {"a", "b"}


@pytest.mark.parametrize("over", OVER)
def test_a_run_without_the_record_is_on_an_axis_of_its_own(
    framed: _Framed, over: Over
) -> None:
    views = run_feature(framed.ds, ViewsFeature(params={"views": framed.mapping(over)}))
    below = framed.below(views)

    supplied = _supplied(framed.ds, below)

    assert supplied.over_views == {S1, S3}
    assert supplied.frame_cameras == supplied.named


def _recorded(ds: Dataset, run: Result) -> dict[str, object]:
    assert run.run_id is not None
    path = feature_run_root(ds, run.feature, run.run_id) / "params.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("over", OVER)
def test_the_record_names_the_camera_and_moves_no_run_id(
    framed: _Framed, over: Over
) -> None:
    views = framed.views_run(over)
    with pytest.MonkeyPatch.context() as context:
        context.delattr(FramedViewsFeature, "_frame_camera_param")
        without = framed.views_run(over, "b")
        unrecorded = _recorded(framed.ds, without)
    other = framed.views_run(over, "b")
    plain = run_feature(framed.ds, ViewsFeature(params={"views": framed.mapping(over)}))

    assert _recorded(framed.ds, views)["_output_frame_camera"] == "a"
    assert "_output_frame_camera" not in unrecorded
    assert other.run_id == without.run_id
    assert _recorded(framed.ds, other)["_output_frame_camera"] == "b"
    assert "_output_frame_camera" not in _recorded(framed.ds, plain)
