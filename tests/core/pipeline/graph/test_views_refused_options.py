"""What validation and a plan refuse of a step that reads several cameras.

A step over views is refused as its run would refuse it, in the run's sentence
and at the recipe's place for it. A requirement of its feature is checked
against the columns of each view, in validation and in the answer an editor
reads before it wires an input.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from pathlib import Path
from typing import ClassVar, Final, Literal

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.column_contract import Column, Requirement
from mosaic.core.pipeline.graph import (
    declaration_catalog,
    input_candidates,
    plan_pipeline,
    validation_report,
)
from mosaic.core.pipeline.graph.validate import check_planned_steps
from mosaic.core.pipeline.graph.wire import Problem
from mosaic.core.pipeline.types import (
    CameraViews,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    NNResult,
    Result,
    SeriesContext,
    SeriesWindow,
)
from mosaic.tracking import register_ops
from tests.helpers import (
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    VIEWS_FEATURE,
    ViewsFeature,
    ViewsParams,
    ViewsReader,
    add_tracks_table,
    dataset_of_cameras,
    recipe_of,
    registered_features,
    registered_views_steps,
    track_table,
    views_step,
)

ENTRY: Final[Entry] = ("g", "s")

_VARIANTS: Final[Mapping[str, str]] = {
    "a": "trex.0.1-aaaaaaaaaa",
    "b": "trex.0.1-bbbbbbbbbb",
}


class _NoApply(ViewsReader):
    name = "views-probe-no-apply"


class _TwoFieldsParams(ViewsParams):
    other: CameraViews


class _TwoFields(ViewsFeature):
    name = "views-probe-two-fields"
    Params = _TwoFieldsParams


class _Fits(ViewsFeature):
    name = "views-probe-fits"
    fits: ClassVar[bool] = True


class _RevisionParams(ViewsParams):
    labels: GroundTruthLabelsSource


class _Revision(ViewsFeature):
    name = "views-probe-revision"
    Params = _RevisionParams


class _FilteredParams(ViewsParams):
    pair_filter: NNResult | None = None


class _Filtered(ViewsFeature):
    name = "views-probe-filtered"
    Params = _FilteredParams


class _NeedsSpeed(ViewsFeature):
    name = "views-probe-needs-speed"
    requires: ClassVar[tuple[Requirement, ...]] = (Column("speed"),)


class _NeedsTurning(ViewsFeature):
    name = "views-probe-needs-turning"
    requires: ClassVar[tuple[Requirement, ...]] = (Column("angvel"),)


class _NeedsNeighbor(ViewsFeature):
    name = "views-probe-needs-neighbor"
    requires: ClassVar[tuple[Requirement, ...]] = (Column("nn_id"),)


class _NeedsRearing(ViewsFeature):
    name = "views-probe-needs-rearing"
    requires: ClassVar[tuple[Requirement, ...]] = (Column("rearing"),)


class _TakesNone(ViewsFeature):
    """Views whose ``Inputs`` take nothing, so it refuses inputs on its own too."""

    name = "views-probe-takes-none"

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "empty"


class _SeriesParams(ViewsParams):
    series: Literal["entry", "recording"] = "recording"


class _Series(ViewsFeature):
    name = "views-probe-series"
    Params = _SeriesParams

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        return None

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        return df


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    register_ops()
    features = (
        _NoApply,
        _TwoFields,
        _Fits,
        _Revision,
        _Filtered,
        _NeedsSpeed,
        _NeedsTurning,
        _NeedsNeighbor,
        _NeedsRearing,
        _TakesNone,
        _Series,
    )
    with registered_views_steps(), registered_features(*features):
        yield


def _validated(*steps: Mapping[str, JsonValue]) -> tuple[Problem, ...]:
    return validation_report({"steps": [dict(step) for step in steps]}).problems


def _assert_one(found: tuple[Problem, ...], where: str, *sentences: str) -> None:
    assert [(one.step, one.where) for one in found] == [("lined", where)], found
    for sentence in sentences:
        assert sentence in found[0].message


def _literal(**changed: JsonValue) -> dict[str, JsonValue]:
    """A step over two literal variants, with *changed* over its keys."""
    return {**views_step(dict(_VARIANTS)), **changed}


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("filter_start_frame", 1),
        ("filter_end_frame", 9),
        ("filter_start_time", 0.1),
        ("filter_end_time", 0.9),
    ],
)
def test_a_filter_is_refused(argument: str, value: float) -> None:
    found = _validated(_literal(run={argument: value}))

    _assert_one(found, f"run.{argument}", f"{argument} would cut each camera's table")


@pytest.mark.parametrize("feature", [VIEWS_FEATURE, _Series.name])
def test_overlap_is_refused(feature: str) -> None:
    """A feature that reads a recording's series refuses it once too."""
    found = _validated(_literal(feature=feature, run={"overlap_frames": 5}))

    _assert_one(found, "run.overlap_frames", "overlap_frames would be cut")


@pytest.mark.parametrize("named", ["trex", "speed-angvel"])
def test_a_tracks_reference_is_refused(named: str) -> None:
    """Also one to a step that writes no tracks, which no other step could fix."""
    found = _validated(TREX_STEP, SPEED_OF_TREX_STEP, _literal(tracks={"step": named}))

    _assert_one(found, "tracks", "tracks_run_id reaches a tracks input alone")


def test_a_pair_filter_that_names_a_run_is_refused() -> None:
    params: dict[str, JsonValue] = {
        "views": dict(_VARIANTS),
        "pair_filter": {"feature": "nearest-neighbor", "run_id": "0.1-aaaaaaaaaa"},
    }

    found = _validated(_literal(feature=_Filtered.name, params=params))

    _assert_one(found, "params.pair_filter", "pair_filter does not reach")


@pytest.mark.parametrize(
    "inputs",
    [["tracks"], None, [{"step": "speed-angvel"}]],
    ids=["tracks", "omitted", "a step"],
)
@pytest.mark.parametrize("feature", [VIEWS_FEATURE, _TakesNone.name])
def test_inputs_beside_views_are_refused(feature: str, inputs: JsonValue) -> None:
    """An omitted ``inputs`` reads the tracks, so the problem says what to write."""
    step = _literal(feature=feature, inputs=inputs)
    if inputs is None:
        del step["inputs"]

    found = _validated(TREX_STEP, SPEED_OF_TREX_STEP, step)

    _assert_one(found, "inputs", "takes no inputs beside them", 'Write "inputs": []')


def test_refused_inputs_hide_no_other_refusal() -> None:
    step = _literal(feature=_TakesNone.name, run={"filter_start_time": 0.1})
    del step["inputs"]

    found = _validated(step)

    assert [one.where for one in found] == ["inputs", "run.filter_start_time"]


@pytest.mark.parametrize(
    ("feature", "params", "where", "sentence"),
    [
        (_NoApply.name, {}, "params.views", "no apply_views"),
        (
            _TwoFields.name,
            {"other": dict(_VARIANTS)},
            "params.views",
            "CameraViews fields 'views', 'other'",
        ),
        (_Fits.name, {}, "params.views", "fits no model"),
        (
            _Revision.name,
            {"labels": {"revisions": [{"key": "scored"}]}},
            "params.labels",
            "revision of the behavior series",
        ),
    ],
    ids=["no apply_views", "two fields", "fits", "scoring revision"],
)
def test_a_feature_that_cannot_read_views_is_refused(
    feature: str, params: Mapping[str, JsonValue], where: str, sentence: str
) -> None:
    named: dict[str, JsonValue] = {"views": dict(_VARIANTS), **params}

    found = _validated(_literal(feature=feature, params=named))

    _assert_one(found, where, sentence)


_NO_ROWS: Final = "which writes only its sample and an empty table for each entry"


@pytest.mark.parametrize("feature", [VIEWS_FEATURE, _NeedsSpeed.name])
@pytest.mark.parametrize("cameras", [["a", "b"], "all"], ids=["listed", "all"])
def test_a_view_of_a_step_that_writes_no_rows_is_refused(
    cameras: JsonValue, feature: str
) -> None:
    """A view without rows is not reported as lacking a required column too."""
    reference: dict[str, JsonValue] = {"step": "extract-templates", "cameras": cameras}
    found = _validated(
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        TEMPLATES_OF_SPEED_STEP,
        views_step(reference, feature=feature),
    )

    _assert_one(found, "params.views", _NO_ROWS, "'views' has no rows to read")


def test_one_camera_of_a_step_that_writes_no_rows_is_refused() -> None:
    """The planned step of each camera is looked up, and not the first alone."""
    recipe = recipe_of(
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        {**SPEED_OF_TREX_STEP, "id": "read@a", "params": {"step_size": 2}},
        {**TEMPLATES_OF_SPEED_STEP, "id": "read@b"},
        views_step({"step": "read@a", "cameras": ["a", "b"]}),
    )

    found = check_planned_steps(recipe, declaration_catalog(), tracks={})

    _assert_one(found, "params.views", "'read@b' runs extract-templates", _NO_ROWS)


def _dataset(base: Path, *cameras: str) -> Dataset:
    return dataset_of_cameras(base, {ENTRY: list(cameras)})


@pytest.mark.parametrize(
    ("cameras", "indexed"),
    [(["a", "b"], ["a", "b"]), ("all", ["a", "b"]), ("all", [""])],
    ids=["listed", "all", "all, unexpanded"],
)
def test_a_step_that_reads_views_alone_has_no_problem(
    tmp_path: Path, cameras: JsonValue, indexed: list[str]
) -> None:
    steps = (
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        views_step({"step": "speed-angvel", "cameras": cameras}),
    )
    ds = _dataset(tmp_path, *indexed)

    validated = _validated(*steps)
    planned = plan_pipeline(ds, recipe_of(*steps), refuse=False).problems

    assert validated == ()
    if indexed == [""]:
        # The plan refuses the expansion, and adds nothing about a stand-in.
        _assert_one(planned, "params.views", "a view needs at least two cameras")
    else:
        assert planned == ()


def _of_speed(feature: str, cameras: JsonValue) -> tuple[Mapping[str, JsonValue], ...]:
    reference: dict[str, JsonValue] = {"step": "speed-angvel", "cameras": cameras}
    return (
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        views_step(reference, feature=feature),
    )


@pytest.mark.parametrize("cameras", [["a", "b"], "all"], ids=["listed", "all"])
def test_views_that_hold_a_required_column_have_no_problem(
    cameras: JsonValue,
) -> None:
    report = validation_report(
        {"steps": [dict(step) for step in _of_speed(_NeedsSpeed.name, cameras)]}
    )

    assert report.problems == ()
    assert [one for one in report.cautions if one.step == "lined"] == []


@pytest.mark.parametrize(
    ("cameras", "named"),
    [
        (["a", "b"], "cameras 'a' and 'b'"),
        ("all", "each camera of step 'speed-angvel'"),
    ],
    ids=["listed", "all"],
)
def test_views_without_a_required_column_are_refused(
    cameras: JsonValue, named: str
) -> None:
    found = _validated(*_of_speed(_NeedsNeighbor.name, cameras))

    _assert_one(found, "params.views", "needs 'nn_id'", named)


@pytest.mark.parametrize(
    ("feature", "views"),
    [
        (_NeedsTurning.name, None),
        (
            _NeedsSpeed.name,
            {
                camera: {"feature": "speed-angvel", "run_id": f"0.1-{camera * 10}"}
                for camera in ("a", "b")
            },
        ),
    ],
    ids=["possible", "unknown"],
)
def test_a_column_that_a_view_may_hold_is_one_caution(
    feature: str, views: JsonValue
) -> None:
    steps = (
        _of_speed(feature, ["a", "b"])
        if views is None
        else (views_step(views, feature=feature),)
    )

    report = validation_report({"steps": [dict(step) for step in steps]})

    assert report.problems == ()
    places = [(one.step, one.where) for one in report.cautions]
    assert places.count(("lined", "params.views")) == 1


def test_the_view_that_lacks_a_required_column_is_named(tmp_path: Path) -> None:
    """A plan reads the columns of each variant, and camera ``b`` has no rearing."""
    ds = _dataset(tmp_path, "a", "b")
    for camera, variant in _VARIANTS.items():
        table = track_table(*ENTRY)
        if camera == "a":
            table["rearing"] = 0.0
        add_tracks_table(ds, variant, table, camera=camera)
    recipe = recipe_of(views_step(dict(_VARIANTS), feature=_NeedsRearing.name))

    found = plan_pipeline(ds, recipe, refuse=False).problems

    _assert_one(found, "params.views", "needs 'rearing'", "camera 'b'")
    assert "'a'" not in found[0].message


@pytest.mark.parametrize("cameras", [["a", "b"], "all"], ids=["listed", "all"])
@pytest.mark.parametrize(
    ("feature", "needed"),
    [
        (_NeedsSpeed.name, []),
        (_NeedsTurning.name, [("angvel", "possible")]),
        (_NeedsNeighbor.name, [("nn_id", "absent")]),
    ],
    ids=["held", "possible", "absent"],
)
def test_an_editor_is_offered_no_input_beside_views(
    feature: str, needed: list[tuple[str, str]], cameras: JsonValue
) -> None:
    """The requirements are answered from the views, as validation checks them."""
    supplier: dict[str, JsonValue] = {
        "id": "nearest",
        "type": "feature",
        "feature": "nearest-neighbor",
    }
    steps = (*_of_speed(feature, cameras), supplier)

    found = input_candidates(recipe_of(*steps), "lined")

    still = [(one.need.label, one.status) for one in found.still_needs]
    assert [(label.strip("'"), status) for label, status in still] == needed
    assert set(found.candidates) == {"tracks", "trex", "speed-angvel", "nearest"}
    assert "nn_id" in found.candidates["nearest"].supplies
    for candidate in found.candidates.values():
        assert not candidate.allowed
        assert "takes no inputs beside them" in candidate.reason
        assert candidate.meets == ()


@pytest.mark.parametrize(
    ("feature", "status"),
    [(_NeedsNeighbor.name, "absent"), (_NeedsRearing.name, "unknown")],
    ids=["absent over unknown", "unknown over possible"],
)
def test_an_editor_is_given_the_least_that_any_view_answers(
    feature: str, status: str
) -> None:
    """Camera ``a`` reads a stored run of unknown columns, and ``b`` the tracks."""
    views: dict[str, JsonValue] = {
        "a": {"feature": "speed-angvel", "run_id": "0.1-aaaaaaaaaa"},
        "b": _VARIANTS["b"],
    }

    found = input_candidates(recipe_of(views_step(views, feature=feature)), "lined")

    assert [one.status for one in found.still_needs] == [status]


@pytest.mark.parametrize(
    "views",
    [
        {"step": "speed-angvel"},
        {},
        {"a": 5},
        {"step": "extract-templates", "cameras": "all"},
    ],
    ids=["no cameras", "empty", "malformed", "no rows"],
)
def test_an_editor_is_told_unknown_while_the_views_name_no_readable_camera(
    views: JsonValue,
) -> None:
    steps = (
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        TEMPLATES_OF_SPEED_STEP,
        views_step(views, feature=_NeedsNeighbor.name),
    )

    found = input_candidates(recipe_of(*steps), "lined")

    assert [one.status for one in found.still_needs] == ["unknown"]
