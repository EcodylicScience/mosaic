"""A feature step that reads the tracks and names no step that writes them.

Where an entry of several cameras holds one tracks variant per camera, all of one
recipe, the plan has such a step once per camera, each reading the variant of its
camera. Any other choice between two variants of an entry is refused, and a step that
has no choice to make is planned as it was.
"""

from __future__ import annotations

import shutil
from collections.abc import Generator, Iterable, Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.derive_columns import DeriveColumns
from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    Problem,
    Recipe,
    RecipeRefused,
    Request,
    StepRefused,
    plan_pipeline,
    plan_wire,
    run_pipeline,
)
from mosaic.core.pipeline.graph.step_preflight import refuse_mixed_schemas
from mosaic.core.pipeline.index import DriftReads
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import TracksCameras
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_SOURCE,
    IN_BOUT_NAME,
    OPTIONAL_IN_BOUT_SOURCE,
    FramedViewsFeature,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    add_recorded_variant,
    add_tracks_table,
    camera_variant,
    dataset_of_cameras,
    emptied_steps,
    index_boris_labels,
    problem_places,
    recipe_of,
    registered_features,
    speed_references,
    views_step,
    ViewsBelow,
    ViewsFeature,
    step_targets,
    track_table,
    trex_step_variant,
)

register_ops()

S1: Final = ("train", "s1")
S2: Final = ("train", "s2")
S3: Final = ("train", "s3")
S4: Final = ("train", "s4")
ONLY_A: Final = Scope(entries=[("train", "s1", "a")])
CONVERSION: Final = "convert-trex_npz.0.2-aaaaaaaaaa"
SPEED: Final[Mapping[str, JsonValue]] = {
    "id": "speed-angvel",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
RECIPE: Final = recipe_of(SPEED)
CHAIN: Final = recipe_of(SPEED, TEMPLATES_OF_SPEED_STEP)
PER_CAMERA: Final = ("speed-angvel@a", "speed-angvel@b")


def _ids(plan: Plan) -> tuple[str, ...]:
    return tuple(planned.step_id for planned in plan.steps)


def _variants(plan: Plan) -> dict[str, str | None]:
    """The tracks variant that each step of *plan* is told to read."""
    return {planned.step_id: planned.spec.tracks_run_id for planned in plan.steps}


def _run_ids(plan: Plan) -> dict[str, str | None]:
    return {planned.step_id: planned.run_id for planned in plan.steps}


def _tracked(ds: Dataset, *entries: Entry, cameras: str = "ab") -> dict[str, str]:
    """Track *entries* once from each of *cameras*, and return the variants."""
    return {name: trex_step_variant(ds, *entries, camera=name) for name in cameras}


def _of_another_recipe(ds: Dataset, *entries: Entry, camera: str = "") -> str:
    return add_recorded_variant(
        ds, "trex", *entries, camera=camera, settings={"threshold": 2}
    )


def _derived(ds: Dataset, source: str, entry: Entry) -> str:
    """A table that a resampling made from the table of *source*."""
    run_id = "resample-tracks.0.1-1111111111"
    made_from = tracks_variant_root(ds.get_root("tracks"), source)
    add_tracks_table(
        ds,
        run_id,
        track_table(*entry),
        source=made_from / f"{make_entry_key(*entry)}.parquet",
        consumed_source_roots=("tracks",),
    )
    return run_id


def _refused(ds: Dataset, request: Request | None = None) -> StepRefused:
    """The refusal of a plan that cannot choose between variants."""
    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(ds, RECIPE, request=request)
    assert raised.value.reason == "variant_ambiguous"
    return raised.value


def _variants_refused(refusal: StepRefused) -> object:
    assert refusal.detail is not None
    return refusal.detail["variants"]


def _request(camera_targets: Mapping[str, Iterable[Entry]]) -> Request:
    """The request that recorded the steps and the entries of *camera_targets*."""
    return Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ",
        recipe_digest="0" * 16,
        step_executions={
            step_id: f"01HZZZZZZZZZZZZZZZZZZZZZ{index:02d}"
            for index, step_id in enumerate(camera_targets)
        },
        camera_targets={name: sorted(held) for name, held in camera_targets.items()},
    )


def _recorded(plan: Plan) -> Request:
    """The request that a submission of *plan* records."""
    request = _request(dict.fromkeys(_ids(plan), ()))
    targets = {name: sorted(held) for name, held in plan.camera_targets.items()}
    return request.model_copy(
        update={"camera_targets": targets, "step_scopes": dict(plan.step_scopes)}
    )


@pytest.fixture
def two_cameras(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``, with no tracks."""
    return dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``, and ``s2`` of one, with no tracks."""
    return dataset_of_cameras(tmp_path / "mixed", {S1: ["a", "b"], S2: ["c"]})


# --- One step per camera ---------------------------------------------------------


def test_a_step_is_planned_once_per_camera_variant_of_one_recipe(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)

    plan = plan_pipeline(two_cameras, RECIPE)

    assert _ids(plan) == PER_CAMERA
    assert plan.expansions == {"speed-angvel": PER_CAMERA}
    assert _variants(plan) == {
        f"speed-angvel@{name}": variant for name, variant in variants.items()
    }
    assert step_targets(plan) == dict.fromkeys(PER_CAMERA, frozenset({S1}))
    for name, variant in variants.items():
        named = plan_pipeline(two_cameras, RECIPE, tracks_run_id=variant)
        assert _ids(named) == ("speed-angvel",)
        run_id = plan.step(f"speed-angvel@{name}").run_id
        assert run_id == named.step("speed-angvel").run_id


def test_the_steps_that_read_it_follow_camera_for_camera(two_cameras: Dataset) -> None:
    _ = _tracked(two_cameras, S1)

    plan = plan_pipeline(two_cameras, CHAIN)

    assert _ids(plan) == (*PER_CAMERA, "extract-templates@a", "extract-templates@b")
    assert plan.step("extract-templates@a").parents == ("speed-angvel@a",)


def test_a_tracker_row_that_names_no_camera_is_no_candidate(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)
    without = plan_pipeline(two_cameras, RECIPE)
    blank = _of_another_recipe(two_cameras, S1)

    plan = plan_pipeline(two_cameras, RECIPE)

    assert _run_ids(plan) == _run_ids(without)
    assert set(_variants(plan).values()) == set(variants.values())
    read = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=blank)
    assert read.run_id not in _run_ids(plan).values()


def test_a_step_keeps_the_entries_of_one_camera_under_their_variant(
    mixed: Dataset, tmp_path: Path
) -> None:
    _ = _tracked(mixed, S1)
    variant = trex_step_variant(mixed, S2)
    alone = dataset_of_cameras(tmp_path / "alone", {S2: ["c"]})
    assert trex_step_variant(alone, S2) == variant

    plan = plan_pipeline(mixed, RECIPE)

    assert _ids(plan) == ("speed-angvel", *PER_CAMERA)
    assert step_targets(plan)["speed-angvel"] == {S2}
    assert _variants(plan)["speed-angvel"] == variant
    named = plan_pipeline(alone, RECIPE, tracks_run_id=variant)
    assert plan.step("speed-angvel").run_id == named.step("speed-angvel").run_id


def test_each_camera_covers_the_entries_that_hold_its_variant(tmp_path: Path) -> None:
    """``s3`` is tracked from one of its cameras, and ``s4`` holds no tracks."""
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"], S4: ["a", "b"]}
    )
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S3, camera="a")

    assert step_targets(plan_pipeline(ds, RECIPE)) == {
        "speed-angvel@a": {S1, S3},
        "speed-angvel@b": {S1},
    }
    named = plan_pipeline(ds, RECIPE, scope=Scope(entries=[S1, S3, S4]))
    assert step_targets(named) == {
        "speed-angvel@a": {S1, S3, S4},
        "speed-angvel@b": {S1, S4},
    }


def test_a_step_that_no_step_reads_is_planned_once(two_cameras: Dataset) -> None:
    """The templates are bound, so nothing chooses the tracks of the speed."""
    variant = _tracked(two_cameras, S1)["a"]
    _ = run_pipeline(two_cameras, CHAIN, tracks_run_id=variant)
    ran = plan_pipeline(two_cameras, CHAIN, tracks_run_id=variant).steps[1]
    bound = BoundRef(feature=ran.storage_name, run_id=str(ran.run_id))

    plan = plan_pipeline(two_cameras, CHAIN, bind={"extract-templates": bound})

    assert _ids(plan) == ("speed-angvel", "extract-templates")
    assert plan.problems == ()
    assert plan.step("speed-angvel").run_id is None
    assert plan.step("speed-angvel").unread


def test_a_run_over_the_variant_of_a_camera_completes_its_step(
    two_cameras: Dataset,
) -> None:
    _ = _tracked(two_cameras, S1)
    plan = plan_pipeline(two_cameras, RECIPE)

    for step_id, variant in _variants(plan).items():
        ran = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=variant)
        assert ran.run_id == plan.step(step_id).run_id

    assert plan_pipeline(two_cameras, RECIPE).is_complete


# --- No choice to make -----------------------------------------------------------


def test_entries_of_one_camera_are_read_with_no_variant_named(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"], S2: ["c"]})
    _ = trex_step_variant(ds, S1)
    _ = _of_another_recipe(ds, S2)

    plan = plan_pipeline(ds, RECIPE)

    assert plan.expansions == {}
    assert _variants(plan) == {"speed-angvel": None}


def test_an_entry_tracked_from_one_camera_is_read_with_no_variant_named(
    two_cameras: Dataset,
) -> None:
    _ = _tracked(two_cameras, S1, cameras="a")

    plan = plan_pipeline(two_cameras, RECIPE)

    assert _variants(plan) == {"speed-angvel": None}
    assert plan.expansions == {}
    direct = run_feature(two_cameras, SpeedAngvel())
    assert plan.step("speed-angvel").run_id == direct.run_id


def test_the_caution_on_unknown_cameras_outlives_the_per_camera_steps(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]}
    )
    blank = trex_step_variant(ds, S1, S2, S3)
    recipe = recipe_of(TREX_STEP, SPEED)

    before = plan_pipeline(ds, recipe)

    assert "speed-angvel" not in before.expansions
    assert before.unknown_camera == {S1: (blank,), S3: (blank,)}

    variants = _tracked(ds, S1)
    after = plan_pipeline(ds, recipe)

    assert after.expansions["speed-angvel"] == ("speed-angvel", *PER_CAMERA)
    found = _variants(after)
    assert found["speed-angvel"] == blank
    assert {name: found[f"speed-angvel@{name}"] for name in "ab"} == variants
    assert step_targets(after)["speed-angvel@a"] == {S1}
    assert after.unknown_camera == {S3: (blank,)}
    named = plan_pipeline(ds, RECIPE, scope=Scope(entries=[S1, S3]))
    assert named.unknown_camera == {S3: (blank,)}


# --- A choice that nothing settles -----------------------------------------------


def test_camera_variants_of_two_recipes_are_refused(two_cameras: Dataset) -> None:
    a = trex_step_variant(two_cameras, S1, camera="a")
    b = _of_another_recipe(two_cameras, S1, camera="b")

    assert _variants_refused(_refused(two_cameras)) == sorted([a, b])
    assert _ids(plan_pipeline(two_cameras, RECIPE, refuse=False)) == ("speed-angvel",)


def test_a_conversion_beside_the_camera_variants_is_a_candidate(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)
    add_tracks_table(two_cameras, CONVERSION, track_table(*S1))

    refused = _variants_refused(_refused(two_cameras))

    assert refused == sorted([*variants.values(), CONVERSION])


def test_a_table_made_from_tracks_of_unknown_camera_is_a_candidate(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)
    derived = _derived(two_cameras, _of_another_recipe(two_cameras, S1), S1)

    refused = _variants_refused(_refused(two_cameras))

    assert refused == sorted([*variants.values(), derived])


@pytest.mark.parametrize(("recorded", "row"), [("b", "a"), ("", "b")])
def test_a_row_that_names_another_camera_than_its_record_is_no_camera_variant(
    two_cameras: Dataset, recorded: str, row: str
) -> None:
    settings: dict[str, object] = {"threshold": 1}
    _ = add_recorded_variant(two_cameras, "trex", S1, camera="a", settings=settings)
    _ = add_recorded_variant(
        two_cameras, "trex", S1, camera=recorded, row_camera=row, settings=settings
    )

    _ = _refused(two_cameras)


def test_a_choice_over_an_entry_of_one_camera_plans_no_step_per_camera(
    mixed: Dataset,
) -> None:
    """``s1`` holds the tracks of one camera, and ``s2`` two variants."""
    _ = _tracked(mixed, S1, cameras="a")
    held = sorted([trex_step_variant(mixed, S2), _of_another_recipe(mixed, S2)])

    assert _variants_refused(_refused(mixed)) == held
    assert _ids(plan_pipeline(mixed, RECIPE, refuse=False)) == ("speed-angvel",)


def test_entries_of_one_camera_with_two_variants_are_refused_beside_the_cameras(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["c"]})
    _ = _tracked(ds, S1)
    held = sorted([trex_step_variant(ds, S2), _of_another_recipe(ds, S3)])

    refusal = _refused(ds)

    assert refusal.step_id == "speed-angvel"
    assert _variants_refused(refusal) == held
    plan = plan_pipeline(ds, RECIPE, refuse=False)
    assert problem_places(plan) == [("speed-angvel", "tracks")]
    assert plan.step("speed-angvel").run_id is None
    assert plan.step("speed-angvel@a").run_id is not None


def test_entries_of_one_camera_without_tracks_are_a_problem_beside_the_cameras(
    mixed: Dataset,
) -> None:
    _ = _tracked(mixed, S1)

    plan = plan_pipeline(mixed, RECIPE, scope=Scope(entries=[S1, S2]), refuse=False)

    assert _ids(plan) == ("speed-angvel", *PER_CAMERA)
    assert problem_places(plan) == [("speed-angvel", "tracks")]
    assert "train:s2, hold no tracks" in plan.problems[0].message


# --- What a request names --------------------------------------------------------


def test_a_variant_that_the_request_names_is_the_one_read(two_cameras: Dataset) -> None:
    variants = _tracked(two_cameras, S1)

    plan = plan_pipeline(two_cameras, RECIPE, tracks_run_id=variants["b"])

    assert _variants(plan) == {"speed-angvel": variants["b"]}


def test_a_step_scope_on_the_recipe_step_narrows_each_camera(tmp_path: Path) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]}
    )
    _ = _tracked(ds, S1, S3)
    _ = trex_step_variant(ds, S2)

    plan = plan_pipeline(ds, RECIPE, step_scopes={"speed-angvel": Scope(entries=[S1])})

    assert step_targets(plan) == {
        "speed-angvel": frozenset(),
        "speed-angvel@a": {S1},
        "speed-angvel@b": {S1},
    }
    assert emptied_steps(plan) == {"speed-angvel"}


def test_a_pin_names_one_camera(two_cameras: Dataset) -> None:
    variants = _tracked(two_cameras, S1)
    _ = run_pipeline(two_cameras, CHAIN, tracks_run_id=variants["a"])
    fitted = plan_pipeline(two_cameras, CHAIN, tracks_run_id=variants["a"])
    run_id = fitted.step("extract-templates").run_id
    assert run_id is not None

    plan = plan_pipeline(two_cameras, CHAIN, pins={"extract-templates@a": run_id})

    assert plan.pinned == {"extract-templates@a"}
    assert plan.step("extract-templates@a").is_complete
    assert plan.step("extract-templates@b").run_id != run_id
    # The plan has the step, and its feature fits nothing that a pin could keep.
    speed = str(fitted.step("speed-angvel").run_id)
    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(two_cameras, CHAIN, pins={"speed-angvel@a": speed})
    assert raised.value.reason == "pin_not_fitted"


def test_a_bind_of_a_camera_leaves_the_other_one_planned(two_cameras: Dataset) -> None:
    variants = _tracked(two_cameras, S1)
    run = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=variants["a"])
    bound = BoundRef(feature=run.feature, run_id=str(run.run_id))

    plan = plan_pipeline(two_cameras, CHAIN, bind={"speed-angvel@a": bound})

    assert plan.bound == {"speed-angvel@a"}
    assert _variants(plan)["speed-angvel@b"] == variants["b"]


def test_a_bind_of_the_step_settles_what_it_reads(two_cameras: Dataset) -> None:
    """A bound step reads no tracks, so there is no camera to plan it for."""
    variants = _tracked(two_cameras, S1)
    run = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=variants["a"])
    bound = BoundRef(feature=run.feature, run_id=str(run.run_id))

    plan = plan_pipeline(two_cameras, CHAIN, bind={"speed-angvel": bound})

    assert _ids(plan) == ("speed-angvel", "extract-templates")
    assert plan.step("speed-angvel").run_id == run.run_id


# --- The steps that a request recorded -------------------------------------------


def test_a_recorded_request_reads_the_variants_it_was_planned_with(
    mixed: Dataset,
) -> None:
    _ = _tracked(mixed, S1)
    _ = trex_step_variant(mixed, S2)
    submitted = plan_pipeline(mixed, RECIPE)

    plan = plan_pipeline(mixed, RECIPE, request=_recorded(submitted))

    assert _run_ids(plan) == _run_ids(submitted)
    assert _variants(plan) == _variants(submitted)
    assert step_targets(plan) == step_targets(submitted)


def test_a_recorded_camera_that_gains_a_variant_is_refused(
    two_cameras: Dataset,
) -> None:
    first = _tracked(two_cameras, S1)["a"]
    request = _recorded(plan_pipeline(two_cameras, RECIPE))
    second = _of_another_recipe(two_cameras, S1, camera="a")

    refusal = _refused(two_cameras, request)

    assert refusal.step_id == "speed-angvel@a"
    assert _variants_refused(refusal) == sorted([first, second])
    for named in ("camera 'a'", first, second):
        assert named in str(refusal)
    plan = plan_pipeline(two_cameras, RECIPE, request=request, refuse=False)
    assert problem_places(plan) == [("speed-angvel@a", "tracks")]
    assert plan.step("speed-angvel@a").run_id is None
    assert plan.step("speed-angvel@b").run_id is not None


def test_a_recorded_camera_without_its_variant_is_refused(
    two_cameras: Dataset,
) -> None:
    _ = _tracked(two_cameras, S1, cameras="a")
    request = _request(dict.fromkeys(PER_CAMERA, [S1]))

    refusal = _refused(two_cameras, request)

    assert refusal.step_id == "speed-angvel@b"
    assert _variants_refused(refusal) == []


def test_recorded_cameras_tracked_with_two_recipes_are_refused(
    two_cameras: Dataset,
) -> None:
    a = trex_step_variant(two_cameras, S1, camera="a")
    b = _of_another_recipe(two_cameras, S1, camera="b")
    request = _request(dict.fromkeys(PER_CAMERA, [S1]))

    assert _variants_refused(_refused(two_cameras, request)) == sorted([a, b])


def test_a_recorded_step_whose_entries_of_one_camera_part_is_refused(
    mixed: Dataset,
) -> None:
    _ = _tracked(mixed, S1)
    first = trex_step_variant(mixed, S2)
    request = _recorded(plan_pipeline(mixed, RECIPE))
    second = _of_another_recipe(mixed, S2)

    refusal = _refused(mixed, request)

    assert refusal.step_id == "speed-angvel"
    assert _variants_refused(refusal) == sorted([first, second])


def test_a_camera_tracked_after_the_submission_changes_no_recorded_step(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b", "x"]})
    _ = _tracked(ds, S1)
    submitted = plan_pipeline(ds, RECIPE)
    _ = _of_another_recipe(ds, S1, camera="x")

    plan = plan_pipeline(ds, RECIPE, request=_recorded(submitted))

    assert _run_ids(plan) == _run_ids(submitted)


# --- The cameras that a scope names ----------------------------------------------


def test_a_camera_scope_plans_the_named_camera_under_its_run(
    two_cameras: Dataset,
) -> None:
    _ = _tracked(two_cameras, S1)
    whole = plan_pipeline(two_cameras, RECIPE)

    plan = plan_pipeline(two_cameras, RECIPE, scope=ONLY_A)

    assert _ids(plan) == ("speed-angvel@a",)
    assert plan.problems == ()
    assert plan.step("speed-angvel@a").run_id == whole.step("speed-angvel@a").run_id


def test_a_camera_scope_refuses_the_only_tracks_of_another_camera(
    two_cameras: Dataset,
) -> None:
    (variant,) = _tracked(two_cameras, S1, cameras="b").values()

    plan = plan_pipeline(two_cameras, RECIPE, scope=ONLY_A, refuse=False)

    assert problem_places(plan) == [("speed-angvel", "tracks")]
    message = plan.problems[0].message
    for named in ("train:s1", "camera 'a'", "camera 'b'", variant):
        assert named in message
    with pytest.raises(RecipeRefused, match="camera 'b'"):
        _ = plan_pipeline(two_cameras, RECIPE, scope=ONLY_A)


@pytest.mark.parametrize("camera", ["a", ""], ids=["named", "no-camera"])
def test_a_camera_scope_reads_tracks_of_its_camera_and_of_none(
    two_cameras: Dataset, camera: str
) -> None:
    if camera:
        _ = trex_step_variant(two_cameras, S1, camera=camera)
    else:
        add_tracks_table(two_cameras, CONVERSION, track_table(*S1))

    plan = plan_pipeline(two_cameras, RECIPE, scope=ONLY_A)

    assert _variants(plan) == {"speed-angvel": None}
    assert _run_ids(plan) == _run_ids(plan_pipeline(two_cameras, RECIPE))


def test_a_camera_scope_refuses_a_named_variant_of_another_camera(
    two_cameras: Dataset,
) -> None:
    variant = _tracked(two_cameras, S1)["b"]

    plan = plan_pipeline(
        two_cameras, RECIPE, scope=ONLY_A, tracks_run_id=variant, refuse=False
    )

    assert problem_places(plan) == [("speed-angvel", "tracks")]
    assert variant in plan.problems[0].message
    whole = plan_pipeline(
        two_cameras, RECIPE, scope=Scope(entries=[S1]), tracks_run_id=variant
    )
    assert whole.problems == ()


def test_an_entry_without_tracks_of_the_named_camera_is_a_problem_beside_others(
    tmp_path: Path,
) -> None:
    """The step of ``b`` covers ``s3`` alone, which has tracks of ``a``."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S3, camera="a")
    scope = Scope(entries=[("train", "s1", "a"), ("train", "s3", "b")])

    plan = plan_pipeline(ds, RECIPE, scope=scope, refuse=False)

    assert step_targets(plan) == {"speed-angvel@a": {S1}, "speed-angvel@b": {S3}}
    assert problem_places(plan) == [("speed-angvel@b", "tracks")]
    message = plan.problems[0].message
    assert "camera 'b' of train:s3, which has tracks of camera 'a' alone" in message
    narrowed = plan_pipeline(
        ds, RECIPE, scope=scope, step_scopes={"speed-angvel": Scope(entries=[S1])}
    )
    assert narrowed.problems == ()


@pytest.mark.parametrize(
    ("named", "tracked", "place", "said"),
    [
        ("a", "bc", "speed-angvel@a", "'a' of train:s1, which has tracks of cameras"),
        ("ac", "ab", "speed-angvel@c", "'c' of train:s1, which has tracks of cameras"),
        ("ac", "a", "speed-angvel", "'c' of train:s1, which has tracks of camera 'a'"),
    ],
)
def test_a_named_camera_without_tracks_is_a_problem_beside_the_others(
    tmp_path: Path, named: str, tracked: str, place: str, said: str
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b", "c"]})
    variants = _tracked(ds, S1, cameras=tracked)
    scope = Scope(entries=[("train", "s1", camera) for camera in named])

    plan = plan_pipeline(ds, CHAIN, scope=scope, refuse=False)

    assert problem_places(plan) == [(place, "tracks")]
    assert said in plan.problems[0].message
    assert (plan.step(place).run_id is None) is (place != "speed-angvel")
    for camera in tracked:
        assert repr(camera) in plan.problems[0].message
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, CHAIN, scope=scope)
    run = run_feature(ds, SpeedAngvel(), tracks_run_id=variants[tracked[0]])
    bound = BoundRef(feature=run.feature, run_id=str(run.run_id))
    served = plan_pipeline(ds, CHAIN, scope=scope, bind={"speed-angvel": bound})
    assert served.problems == ()


def test_a_named_camera_without_a_name_has_no_tracks(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b", ""]})
    _ = _tracked(ds, S1)

    def refused(*cameras: str) -> str:
        scope = Scope(entries=[("train", "s1", camera) for camera in cameras])
        plan = plan_pipeline(ds, RECIPE, scope=scope, refuse=False)
        assert problem_places(plan) == [("speed-angvel", "tracks")]
        return plan.problems[0].message

    for message in (refused(""), refused("a", "")):
        assert "the scope names a camera without a name of train:s1" in message


@pytest.mark.parametrize("cameras", ["b", "ab"])
def test_a_camera_that_the_entry_does_not_list_is_one_problem(
    two_cameras: Dataset, cameras: str
) -> None:
    _ = _tracked(two_cameras, S1, cameras=cameras)
    scope = Scope(entries=[("train", "s1", "z")])

    plan = plan_pipeline(two_cameras, RECIPE, scope=scope, refuse=False)

    assert problem_places(plan) == [("", "scope")]


def test_an_op_that_would_read_another_camera_than_the_scope_names_is_a_problem(
    two_cameras: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    (variant,) = _tracked(two_cameras, S1, cameras="b").values()
    index_boris_labels(two_cameras, two_cameras.base_dir / "uploads", observation="s1")
    labels: dict[str, JsonValue] = {
        "id": "labels",
        "type": "op",
        "kind": "convert-labels",
        "params": {"kind": "behavior", "source_format": "boris_pandas_pickle"},
    }

    plan = plan_pipeline(two_cameras, recipe_of(labels), scope=ONLY_A, refuse=False)

    assert problem_places(plan) == [("labels", "params.tracks_run_id")]
    assert variant in plan.problems[0].message
    whole = plan_pipeline(two_cameras, recipe_of(labels))
    assert whole.problems == ()


# --- A step that follows the cameras of a step that it reads ---------------------


FOLLOWING: Final = recipe_of(
    TREX_STEP,
    {
        "id": "above",
        "type": "feature",
        "feature": "heading",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
        "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
    },
    {
        "id": "below",
        "type": "feature",
        "feature": "pair-position",
        "inputs": ["tracks", {"step": "above"}],
    },
)


@pytest.mark.parametrize("named", [False, True], ids=["one-candidate", "request"])
def test_a_step_of_one_camera_never_reads_the_tracks_of_another(
    two_cameras: Dataset, named: bool
) -> None:
    (variant,) = _tracked(two_cameras, S1, cameras="a").values()

    plan = plan_pipeline(
        two_cameras,
        FOLLOWING,
        tracks_run_id=variant if named else None,
        refuse=False,
    )

    assert plan.expansions["below"] == ("below@a", "below@b")
    assert ("below@b", "tracks") in problem_places(plan)
    assert ("below@b", "inputs[1]") not in problem_places(plan)
    assert "below@a" not in {found.step for found in plan.problems}


def test_a_step_reads_the_tracks_of_the_camera_that_it_follows(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)

    plan = plan_pipeline(two_cameras, FOLLOWING, refuse=False)

    found = _variants(plan)
    assert {name: found[f"below@{name}"] for name in "ab"} == variants
    assert "tracks" not in {found.where for found in plan.problems}


def _posed(
    ds: Dataset,
    *entries: Entry,
    cameras: str = "ab",
    shift: float = 0.0,
    std_format: str = "trex_v1",
) -> dict[str, str]:
    """Track *entries* from each of *cameras* with the keypoints of a heading.

    The tables of two cameras differ. *shift* moves the positions of all of them.
    """
    variants = _tracked(ds, *entries, cameras=cameras)
    for camera, variant in variants.items():
        for entry in entries:
            table = track_table(*entry)
            table["X"] += ord(camera) + shift
            for index in range(4):
                table[f"poseX{index}"] = table["X"] + index
                table[f"poseY{index}"] = table["Y"]
            add_tracks_table(ds, variant, table, camera=camera, std_format=std_format)
    return variants


ABOVE: Final[Mapping[str, JsonValue]] = {
    "id": "above",
    "type": "feature",
    "feature": "heading",
    "inputs": ["tracks"],
    "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
}
BELOW: Final[Mapping[str, JsonValue]] = {
    "id": "below",
    "type": "feature",
    "feature": "pair-position",
    "inputs": ["tracks", {"step": "above"}],
}
TREX_OF_A: Final[Mapping[str, JsonValue]] = {
    **TREX_STEP,
    "id": "ta",
    "params": {"detect_type": "background_subtraction", "camera": "a"},
}
ABOVE_OF_A: Final[Mapping[str, JsonValue]] = {**ABOVE, "tracks": {"step": "ta"}}


TREX_OF_B: Final[Mapping[str, JsonValue]] = {
    **TREX_OF_A,
    "id": "tb",
    "params": {"detect_type": "background_subtraction", "camera": "b"},
}
JOINED: Final[Mapping[str, JsonValue]] = {
    "id": "joined",
    "type": "feature",
    "feature": "derive-columns",
    "inputs": [{"step": "speed-angvel"}, {"step": "above"}],
    "params": {"columns": [{"name": "turned", "expr": "ANGLE + 1"}]},
}


def _resampled(params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "id": "resampled",
        "type": "op",
        "kind": "resample-tracks",
        "params": {"target_fps": 10, **params},
    }


def _above_of(ds: Dataset, variant: str) -> BoundRef:
    """The stored run of ``above`` over the tracks of *variant*."""
    _ = run_pipeline(ds, recipe_of(ABOVE), tracks_run_id=variant)
    (ran,) = plan_pipeline(ds, recipe_of(ABOVE), tracks_run_id=variant).steps
    return BoundRef(feature=ran.storage_name, run_id=str(ran.run_id))


@pytest.mark.parametrize(
    ("steps", "place", "brought"),
    [
        (
            (TREX_OF_A, ABOVE_OF_A, BELOW),
            "below@b",
            "its tracks are of camera 'b' and step 'above' is of camera 'a'",
        ),
        (
            (TREX_OF_A, ABOVE_OF_A, SPEED, JOINED),
            "joined@b",
            "step 'speed-angvel@b' is of camera 'b' and step 'above' is of camera 'a'",
        ),
        (
            (TREX_STEP, TREX_OF_A, ABOVE_OF_A, {**BELOW, "tracks": {"step": "trex"}}),
            "below@b",
            "its tracks are of camera 'b' and step 'above' is of camera 'a'",
        ),
        (
            (TREX_OF_A, TREX_OF_B, ABOVE_OF_A, {**BELOW, "tracks": {"step": "tb"}}),
            "below",
            "its tracks are of camera 'b' and step 'above' is of camera 'a'",
        ),
    ],
    ids=["no-reference", "two-features", "expanded-reference", "named-reference"],
)
def test_a_join_of_the_rows_of_two_cameras_is_a_problem(
    two_cameras: Dataset,
    steps: tuple[Mapping[str, JsonValue], ...],
    place: str,
    brought: str,
) -> None:
    _ = _posed(two_cameras, S1)
    recipe = recipe_of(*steps)

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert problem_places(plan) == [(place, "inputs[1]")]
    assert f"In train:s1, {brought}. " in plan.problems[0].message
    with pytest.raises(RecipeRefused, match="rows of several cameras"):
        _ = plan_pipeline(two_cameras, recipe)


def test_the_remedies_of_a_join_of_two_cameras_can_be_followed(
    two_cameras: Dataset,
) -> None:
    _ = _posed(two_cameras, S1)
    of_a: Mapping[str, JsonValue] = {"tracks": {"step": "ta"}}

    for recipe in (
        recipe_of(TREX_OF_A, ABOVE_OF_A, {**BELOW, **of_a}),
        recipe_of(ABOVE, BELOW),
        recipe_of(TREX_OF_A, ABOVE_OF_A, {**SPEED, **of_a}, JOINED),
    ):
        assert plan_pipeline(two_cameras, recipe).problems == ()


@pytest.mark.parametrize("followed", ["ta", "tb"])
def test_a_join_that_ends_with_the_tracks_names_the_step_that_it_joins(
    two_cameras: Dataset, followed: str
) -> None:
    _ = _posed(two_cameras, S1)
    last: dict[str, JsonValue] = {**BELOW, "inputs": [{"step": "above"}, "tracks"]}
    of_b: dict[str, JsonValue] = {**last, "tracks": {"step": "tb"}}
    tracked = (TREX_OF_A, TREX_OF_B)

    free = plan_pipeline(
        two_cameras, recipe_of(*tracked, ABOVE_OF_A, last), refuse=False
    )
    named = plan_pipeline(
        two_cameras, recipe_of(*tracked, ABOVE_OF_A, of_b), refuse=False
    )

    assert problem_places(free) == [("below@b", "inputs[1]")]
    assert "tracks for 'above', or let 'above' be" in free.problems[0].message
    assert problem_places(named) == [("below", "inputs[1]")]
    assert "that it joins, such as 'above', name" in named.problems[0].message
    follows: dict[str, JsonValue] = {"tracks": {"step": followed}}
    remedied = recipe_of(*tracked, {**ABOVE, **follows}, {**last, **follows})
    assert plan_pipeline(two_cameras, remedied).problems == ()


@pytest.mark.parametrize("named", [False, True], ids=["one-candidate", "request"])
def test_a_step_that_is_not_expanded_joins_no_two_cameras(
    two_cameras: Dataset, named: bool
) -> None:
    variants = _posed(two_cameras, S1, cameras="ab" if named else "b")
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW)

    plan = plan_pipeline(
        two_cameras,
        recipe,
        tracks_run_id=variants["b"] if named else None,
        refuse=False,
    )

    assert _ids(plan) == ("ta", "above", "below")
    assert problem_places(plan) == [("below", "inputs[1]")]


def test_a_join_of_the_rows_of_one_camera_keeps_its_run(two_cameras: Dataset) -> None:
    """The run that the features compute when they are called one after the other."""
    _ = _posed(two_cameras, S1, cameras="a")

    plan = plan_pipeline(two_cameras, recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW))

    assert plan.problems == ()
    above = run_feature(
        two_cameras,
        HeadingFeature(params={"method": "two_point", "front_idx": 0, "rear_idx": 3}),
    )
    inputs = PairPositionFeatures.Inputs(("tracks", above))
    below = run_feature(two_cameras, PairPositionFeatures(inputs))
    assert plan.step("below").run_id == below.run_id


def test_a_scope_of_one_camera_joins_the_rows_of_that_camera(
    two_cameras: Dataset,
) -> None:
    _ = _posed(two_cameras, S1)
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW)
    whole = plan_pipeline(two_cameras, recipe, refuse=False)

    plan = plan_pipeline(two_cameras, recipe, scope=ONLY_A)

    assert _ids(plan) == ("ta", "above", "below@a")
    assert plan.step("below@a").run_id == whole.step("below@a").run_id


def test_a_join_with_a_bound_run_of_another_camera_is_a_problem(
    two_cameras: Dataset,
) -> None:
    """The stored run records the variant that it read, and no step names it."""
    run = _above_of(two_cameras, _posed(two_cameras, S1)["a"])

    plan = plan_pipeline(
        two_cameras, recipe_of(ABOVE, BELOW), bind={"above": run}, refuse=False
    )

    assert _ids(plan) == ("above", "below@a", "below@b")
    assert problem_places(plan) == [("below@b", "inputs[1]")]


def test_a_join_with_a_pinned_run_of_another_camera_is_a_problem(
    two_cameras: Dataset,
) -> None:
    variant = _tracked(two_cameras, S1)["a"]
    accelerating = track_table(*S1)
    accelerating["X"] = accelerating["frame"] ** 2
    add_tracks_table(two_cameras, variant, accelerating, camera="a")
    states: dict[str, JsonValue] = {
        "id": "states",
        "type": "feature",
        "feature": "arhmm",
        "inputs": [{"step": "first"}],
        "params": {"n_states": 2, "n_iter": 2, "backend": "numpy"},
    }
    fitted: tuple[Mapping[str, JsonValue], ...] = (
        TREX_OF_A,
        {**SPEED, "id": "first", "tracks": {"step": "ta"}},
        states,
    )
    planned = plan_pipeline(two_cameras, recipe_of(*fitted)).step("states")
    first = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=variant)
    ran = run_feature(
        two_cameras,
        ArHmmFeature(
            ArHmmFeature.Inputs((first,)),
            {"n_states": 2, "n_iter": 2, "backend": "numpy"},
        ),
    )
    assert ran.run_id == planned.run_id
    joined: dict[str, JsonValue] = {
        **JOINED,
        "inputs": [{"step": "speed-angvel"}, {"step": "states"}],
        "params": {"columns": [{"name": "turned", "expr": "speed + 1"}]},
    }

    plan = plan_pipeline(
        two_cameras,
        recipe_of(*fitted, SPEED, joined),
        pins={"states": str(ran.run_id)},
        refuse=False,
    )

    assert plan.pinned == {"states"}
    # A pinned step that is read through inputs is refused in any case.
    assert problem_places(plan) == [
        ("joined@a", "inputs"),
        ("joined@b", "inputs[1]"),
        ("joined@b", "inputs"),
    ]


def test_the_cameras_of_a_stored_run_are_those_of_the_runs_that_it_read(
    two_cameras: Dataset,
) -> None:
    variants = _posed(two_cameras, S1)
    between: dict[str, JsonValue] = {
        **JOINED,
        "id": "between",
        "inputs": [{"step": "above"}],
    }
    chain = recipe_of(ABOVE, between)
    _ = run_pipeline(two_cameras, chain, tracks_run_id=variants["a"])
    ran = plan_pipeline(two_cameras, chain, tracks_run_id=variants["a"]).step("between")
    run = BoundRef(feature=ran.storage_name, run_id=str(ran.run_id))
    below: dict[str, JsonValue] = {**BELOW, "inputs": ["tracks", {"step": "between"}]}

    plan = plan_pipeline(
        two_cameras,
        recipe_of(ABOVE, between, below),
        bind={"between": run},
        refuse=False,
    )

    assert problem_places(plan) == [("below@b", "inputs[1]")]


@pytest.fixture
def crossed(tmp_path: Path) -> tuple[Dataset, BoundRef]:
    """An unpinned run over ``s1`` of camera ``a`` and ``s3`` of camera ``b``.

    The other camera of each entry was tracked after it.
    """
    ds = dataset_of_cameras(tmp_path / "crossed", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _posed(ds, S1, cameras="a")
    _ = _posed(ds, S3, cameras="b")
    ran = run_feature(
        ds,
        HeadingFeature(params={"method": "two_point", "front_idx": 0, "rear_idx": 3}),
    )
    _ = _posed(ds, S1, cameras="b")
    _ = _posed(ds, S3, cameras="a")
    return ds, BoundRef(feature=ran.feature, run_id=str(ran.run_id))


def _tracked_ids(ds: Dataset) -> dict[str, str]:
    """The variant of each camera whose record *ds* holds."""
    reader = TracksCameras(ds)
    return {
        reader.recorded(directory.name): directory.name
        for directory in ds.get_root("tracks").iterdir()
        if directory.is_dir()
    }


def _joined_with(
    crossed: tuple[Dataset, BoundRef], entry: Entry, camera: str
) -> list[tuple[str, str]]:
    """The problems of a join of the bound run with the tracks of *camera*."""
    ds, run = crossed
    tracks = {"a": TREX_OF_A, "b": TREX_OF_B}[camera]
    below: dict[str, JsonValue] = {**BELOW, "tracks": {"step": f"t{camera}"}}
    plan = plan_pipeline(
        ds,
        recipe_of(tracks, ABOVE, below),
        bind={"above": run},
        scope=Scope(entries=[entry]),
        refuse=False,
    )
    return problem_places(plan)


def test_one_input_of_a_run_that_recorded_two_variants_is_no_join(
    crossed: tuple[Dataset, BoundRef],
) -> None:
    ds, run = crossed
    reader: dict[str, JsonValue] = {**JOINED, "inputs": [{"step": "above"}]}

    plan = plan_pipeline(ds, recipe_of(ABOVE, reader), bind={"above": run})

    assert step_targets(plan)["joined"] == {S1, S3}
    assert plan.problems == ()


def test_a_run_that_recorded_two_variants_is_of_the_table_that_its_row_records(
    crossed: tuple[Dataset, BoundRef],
) -> None:
    refused = [("below", "inputs[1]")]

    assert _joined_with(crossed, S1, "a") == []
    assert _joined_with(crossed, S1, "b") == refused
    assert _joined_with(crossed, S3, "a") == refused
    assert _joined_with(crossed, S3, "b") == []


def test_a_run_whose_table_was_written_again_is_of_unknown_camera(
    crossed: tuple[Dataset, BoundRef],
) -> None:
    """Its row records values that neither variant holds, so it joins with any."""
    _ = _posed(crossed[0], S1, cameras="a", shift=1.0)

    assert _joined_with(crossed, S1, "a") == []
    assert _joined_with(crossed, S1, "b") == []


@pytest.mark.parametrize("whole", [False, True], ids=["entry", "variant"])
def test_a_run_whose_table_is_gone_is_of_unknown_camera(
    crossed: tuple[Dataset, BoundRef], whole: bool
) -> None:
    """The table that is left, of ``b``, is not the one that the run read.

    Its row records a digest that no table has now. The table was of ``a``, which
    nothing left says, so the run joins with the tracks of ``b`` too.
    """
    ds, _ = crossed
    variants = _tracked_ids(ds)
    gone = tracks_variant_root(ds.get_root("tracks"), variants["a"])
    if whole:
        shutil.rmtree(gone)
    else:
        (gone / f"{make_entry_key(*S1)}.parquet").unlink()
    assert ds.reindex("tracks", dry_run=False)
    names = DriftReads(ds).tracks_camera_names(variants.values())
    assert names[S1] == {"b"}

    assert _joined_with(crossed, S1, "a") == []
    assert _joined_with(crossed, S1, "b") == []
    assert _joined_with(crossed, S3, "a") == [("below", "inputs[1]")]
    assert _joined_with(crossed, S3, "b") == []


def test_a_run_over_one_camera_keeps_it_when_its_table_is_written_again(
    two_cameras: Dataset,
) -> None:
    run = _above_of(two_cameras, _posed(two_cameras, S1)["a"])
    _ = _posed(two_cameras, S1, cameras="a", shift=1.0)

    assert _joined_with((two_cameras, run), S1, "a") == []
    assert _joined_with((two_cameras, run), S1, "b") == [("below", "inputs[1]")]


def test_tracks_after_a_feature_input_are_not_told_apart_by_the_row(
    tmp_path: Path,
) -> None:
    """The cell of the row starts with that of the feature input."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    variants = {**_posed(ds, S1, cameras="a"), **_posed(ds, S3, cameras="b")}
    above = _above_of(ds, variants["a"])
    rows = Result(feature=above.feature, run_id=str(above.run_id))
    ran = run_feature(
        ds, PairPositionFeatures(PairPositionFeatures.Inputs((rows, "tracks")))
    )
    _ = _posed(ds, S1, cameras="b")

    supplied = DriftReads(ds).supplied_cameras(
        {}, [(ran.feature, str(ran.run_id))], one_per_input=True
    )

    assert supplied.named == {S1: {"a"}}
    assert supplied.unknown == {S1}


def test_a_bound_run_that_joined_two_cameras_is_a_mix(two_cameras: Dataset) -> None:
    """The cameras come from two runs behind it, each of which read one."""
    variants = _posed(two_cameras, S1)
    above = _above_of(two_cameras, variants["a"])
    rows = Result(feature=above.feature, run_id=str(above.run_id))
    speeds = run_feature(two_cameras, SpeedAngvel(), tracks_run_id=variants["b"])
    ran = run_feature(
        two_cameras,
        DeriveColumns(
            DeriveColumns.Inputs((speeds, rows)),
            {"columns": [{"name": "turned", "expr": "ANGLE + 1"}]},
        ),
    )
    reader: dict[str, JsonValue] = {
        **JOINED,
        "id": "reader",
        "inputs": [{"step": "joined"}],
        "params": {"columns": [{"name": "again", "expr": "turned + 1"}]},
    }
    speed: dict[str, JsonValue] = {**SPEED, "tracks": {"step": "tb"}}

    plan = plan_pipeline(
        two_cameras,
        recipe_of(TREX_OF_A, TREX_OF_B, ABOVE_OF_A, speed, JOINED, reader),
        bind={"joined": BoundRef(feature=ran.feature, run_id=str(ran.run_id))},
        refuse=False,
    )

    assert problem_places(plan) == [("reader", "inputs[0]")]
    assert "step 'joined' is of cameras 'a' and 'b'" in plan.problems[0].message


def test_a_step_joins_the_rows_of_two_cameras_through_a_step_between(
    two_cameras: Dataset,
) -> None:
    _ = _posed(two_cameras, S1)
    between: dict[str, JsonValue] = {
        **JOINED,
        "id": "between",
        "inputs": ["tracks", {"step": "above"}],
    }
    last: dict[str, JsonValue] = {**BELOW, "inputs": [{"step": "between"}]}

    plan = plan_pipeline(
        two_cameras, recipe_of(TREX_OF_A, ABOVE_OF_A, between, last), refuse=False
    )

    assert problem_places(plan) == [
        ("between@b", "inputs[1]"),
        ("below@b", "inputs[0]"),
    ]
    assert "Correct step 'between@b'" in plan.problems[1].message


@pytest.mark.parametrize(
    ("tracking", "place"),
    [
        ((TREX_STEP, {**BELOW, "tracks": {"step": "trex"}}), "below@b"),
        (
            (
                TREX_OF_B,
                _resampled({"source_tracks_run_id": {"step": "tb"}}),
                {**BELOW, "tracks": {"step": "resampled"}},
            ),
            "below",
        ),
    ],
    ids=["tracker", "derived"],
)
def test_the_camera_of_tracks_to_be_written_is_that_of_their_step(
    two_cameras: Dataset,
    tracking: tuple[Mapping[str, JsonValue], ...],
    place: str,
) -> None:
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, *tracking)

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert (place, "inputs[1]") in problem_places(plan)
    assert "below@a" not in {found.step for found in plan.problems}


def test_tracks_to_be_derived_are_of_the_camera_of_their_source(
    two_cameras: Dataset,
) -> None:
    variants = _posed(two_cameras, S1, cameras="b")
    source: dict[str, JsonValue] = {"source_tracks_run_id": variants["b"]}
    below: dict[str, JsonValue] = {**BELOW, "tracks": {"step": "resampled"}}
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, _resampled(source), below)

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert ("below", "inputs[1]") in problem_places(plan)


def test_a_join_with_tracks_that_arenas_assigned_is_a_problem(tmp_path: Path) -> None:
    """The written tables say the camera of an entry whose source row is gone."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["a"]})
    _ = _posed(ds, S1, cameras="b")
    source = _posed(ds, S1, S2, cameras="a", std_format="mosaic_v1")["a"]
    layout = ArenaLayout.grid(xs=(0, 200), ys=(0, 200), capacity=None)
    for group, sequence in (S1, S2):
        _ = ds.set_arena_layout(layout, group=group, sequence=sequence)
    params: dict[str, JsonValue] = {"source_tracks_run_id": source}
    _ = run_op(ds, "assign-arenas", params)
    gone = tracks_variant_root(ds.get_root("tracks"), source)
    (gone / f"{make_entry_key(*S1)}.parquet").unlink()
    assert ds.reindex("tracks", dry_run=False)
    arenas: Mapping[str, JsonValue] = {
        "id": "arenas",
        "type": "op",
        "kind": "assign-arenas",
        "params": params,
    }
    below: dict[str, JsonValue] = {**BELOW, "tracks": {"step": "tb"}}
    recipe = recipe_of(
        arenas, {**ABOVE, "tracks": {"step": "arenas"}}, TREX_OF_B, below
    )

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert ("below", "inputs[1]") in problem_places(plan)
    (message,) = [found.message for found in plan.problems if found.step == "below"]
    assert (
        "train:s1, its tracks are of camera 'b' and step 'above' is of camera 'a'"
        in message
    )


@pytest.mark.parametrize("held", ["bound", "pinned"])
def test_each_camera_of_a_resampling_reads_the_variant_of_its_tracker(
    two_cameras: Dataset, held: str
) -> None:
    """A step that keeps a run beside them plans as before."""
    variant = _posed(two_cameras, S1, cameras="a")["a"]
    resampled = _resampled({"source_tracks_run_id": {"step": "trex"}})
    if held == "bound":
        run = _above_of(two_cameras, variant)
        kept, run_id = "above", run.run_id
        recipe = recipe_of(TREX_STEP, resampled, ABOVE)
        plan = plan_pipeline(two_cameras, recipe, bind={kept: run})
    else:
        _ = run_pipeline(two_cameras, CHAIN, tracks_run_id=variant)
        ran = plan_pipeline(two_cameras, CHAIN, tracks_run_id=variant)
        kept, run_id = "extract-templates", str(ran.run_ids["extract-templates"])
        recipe = recipe_of(TREX_STEP, resampled, SPEED, TEMPLATES_OF_SPEED_STEP)
        plan = plan_pipeline(two_cameras, recipe, pins={kept: run_id})

    assert plan.problems == ()
    for camera in ("a", "b"):
        tracked = plan.step(f"trex@{camera}").tracks_variant
        assert tracked
        resample = plan.step(f"resampled@{camera}")
        assert resample.spec.params["source_tracks_run_id"] == tracked
    assert plan.step(kept).run_id == run_id


def test_tracks_that_record_no_camera_are_joined_with_any(two_cameras: Dataset) -> None:
    _ = _posed(two_cameras, S1, cameras="a")
    add_tracks_table(two_cameras, CONVERSION, track_table(*S1))
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW)

    plan = plan_pipeline(two_cameras, recipe, tracks_run_id=CONVERSION)

    assert plan.problems == ()


def test_only_the_entries_of_two_cameras_are_named(tmp_path: Path) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["a"], S3: ["a", "b"]}
    )
    _ = _posed(ds, S1, cameras="b")
    _ = _posed(ds, S2, S3, cameras="a")
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW)

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert problem_places(plan) == [("below", "inputs[1]")]
    assert "train:s1" in plan.problems[0].message
    assert "train:s2" not in plan.problems[0].message
    assert "train:s3" not in plan.problems[0].message


def test_a_stack_of_runs_over_disjoint_entries_joins_no_rows(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _tracked(ds, S1, S3)
    recipe = recipe_of(
        TREX_OF_A,
        TREX_OF_B,
        {**SPEED, "id": "first", "tracks": {"step": "ta"}},
        {**SPEED, "id": "second", "tracks": {"step": "tb"}},
        {
            "id": "scored",
            "type": "feature",
            "feature": "evaluate-labels",
            "inputs": [{"step": "first"}, {"step": "second"}],
            "params": {"labels": {"kind": "behavior"}, "prediction_column": "speed"},
        },
    )
    scopes = {"first": Scope(entries=[S1]), "second": Scope(entries=[S3])}

    plan = plan_pipeline(ds, recipe, step_scopes=scopes, refuse=False)

    assert plan.step("scored").stacked_parents == ("first", "second")
    assert not [each for each in plan.problems if "several cameras" in each.message]


def test_a_step_bound_to_a_run_is_not_checked_for_its_joins(
    two_cameras: Dataset,
) -> None:
    variants = _posed(two_cameras, S1)
    above = _above_of(two_cameras, variants["a"])
    rows = Result(feature=above.feature, run_id=str(above.run_id))
    below = run_feature(
        two_cameras,
        PairPositionFeatures(PairPositionFeatures.Inputs(("tracks", rows))),
        tracks_run_id=variants["a"],
    )

    plan = plan_pipeline(
        two_cameras,
        recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW),
        bind={"below": BoundRef(feature=below.feature, run_id=str(below.run_id))},
        tracks_run_id=variants["b"],
    )

    assert plan.problems == ()


def test_a_step_that_covers_no_entry_of_several_cameras_joins_what_it_reads(
    mixed: Dataset,
) -> None:
    _ = _posed(mixed, S1)
    _ = trex_step_variant(mixed, S2)
    recipe = recipe_of(TREX_OF_A, ABOVE_OF_A, BELOW)
    scopes = {"below": Scope(entries=[S2])}

    plan = plan_pipeline(mixed, recipe, step_scopes=scopes, refuse=False)

    assert "inputs[1]" not in {found.where for found in plan.problems}


def test_a_params_reference_joins_no_rows(two_cameras: Dataset) -> None:
    """The templates of camera ``a`` are fitted once and read by both cameras."""
    _ = _tracked(two_cameras, S1)
    recipe = recipe_of(
        TREX_OF_A,
        {**SPEED, "id": "fitted", "tracks": {"step": "ta"}},
        {**TEMPLATES_OF_SPEED_STEP, "inputs": [{"step": "fitted"}]},
        {
            "id": "scaled",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "fitted"}],
            "params": {"templates": {"step": "extract-templates"}},
        },
        SPEED,
        {
            "id": "embedded",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "speed-angvel"}],
            "params": {"templates": {"step": "extract-templates"}},
        },
    )

    plan = plan_pipeline(two_cameras, recipe, refuse=False)

    assert plan.expansions["embedded"] == ("embedded@a", "embedded@b")
    assert "scaled" not in plan.expansions
    assert not {found.where for found in plan.problems} & {"inputs[0]", "inputs[1]"}
    assert _cautioned(plan) == []


_MARKED: Final = f"def:{IN_BOUT_NAME}"
"""A definition whose ``bouts`` param names another run, whose table it reads."""


def _marked(
    table: JsonValue,
    *,
    step_id: str = "marked",
    inputs: str = "tracks",
) -> Mapping[str, JsonValue]:
    """A step of :data:`_MARKED` that reads *table*, over the tracks or a step."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": _MARKED,
        "inputs": ["tracks" if inputs == "tracks" else {"step": inputs}],
        "params": {"bouts": table},
    }


def _framed(reference: str, views: JsonValue | None = None) -> dict[str, JsonValue]:
    """The step ``lined``, whose rows are on the frames of the camera *reference*."""
    every: JsonValue = {"step": "speed-angvel", "cameras": "all"}
    return views_step(
        every if views is None else views,
        feature=FramedViewsFeature.name,
        reference_camera=reference,
    )


@pytest.fixture
def marking(two_cameras: Dataset) -> Generator[tuple[Dataset, dict[str, str]]]:
    """Two tracked cameras, :data:`_MARKED` defined and the views probes registered."""
    variants = _tracked(two_cameras, S1)
    _ = define_feature(two_cameras, IN_BOUT_NAME, OPTIONAL_IN_BOUT_SOURCE)
    with (
        registered_features(ViewsFeature, FramedViewsFeature, ViewsBelow),
        definition_scope(two_cameras, load=True),
    ):
        yield two_cameras, variants


def _param_cautions(plan: Plan) -> list[Problem]:
    """The cautions of *plan* about a params field, as the CLI and the MCP show."""
    return [
        found for found in plan_wire(plan).cautions if found.where.startswith("params.")
    ]


def _cautioned(plan: Plan) -> list[tuple[str, str]]:
    return [(found.step, found.where) for found in _param_cautions(plan)]


@pytest.mark.parametrize(("reference", "other"), [("a", "b"), ("b", "a")])
def test_a_referred_views_step_of_another_camera_is_a_caution(
    marking: tuple[Dataset, dict[str, str]], reference: str, other: str
) -> None:
    ds, _ = marking
    recipe = recipe_of(SPEED, _framed(reference), _marked({"step": "lined"}))

    plan = plan_pipeline(ds, recipe)

    assert plan.problems == ()
    assert _cautioned(plan) == [(f"marked@{other}", "params.bouts")]
    message = _param_cautions(plan)[0].message
    assert f"step 'lined' is of camera '{reference}'" in message
    assert f"inputs are of camera '{other}'" in message
    assert "train:s1" in message
    assert f"a table on the frames of camera '{other}'" in message


def test_a_referred_step_below_a_views_step_is_of_its_camera(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    ds, _ = marking
    below: Mapping[str, JsonValue] = {
        "id": "below",
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [{"step": "lined"}],
    }
    recipe = recipe_of(SPEED, _framed("a"), below, _marked({"step": "below"}))

    assert _cautioned(plan_pipeline(ds, recipe)) == [("marked@b", "params.bouts")]


def test_a_referred_step_over_the_tracks_of_one_camera_is_a_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    ds, _ = marking
    fitted: Mapping[str, JsonValue] = {
        **SPEED,
        "id": "fitted",
        "tracks": {"step": "ta"},
    }
    recipe = recipe_of(TREX_OF_A, fitted, _marked({"step": "fitted"}))

    assert _cautioned(plan_pipeline(ds, recipe)) == [("marked@b", "params.bouts")]


def test_a_referred_run_of_another_camera_is_a_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    ds, variants = marking
    runs = speed_references(ds, variants)
    lined = run_feature(
        ds,
        FramedViewsFeature(params={"views": runs, "reference_camera": "a"}),
    )
    of_lined: JsonValue = {"feature": lined.feature, "run_id": lined.run_id}
    for run in (dict[str, JsonValue](runs["a"]), of_lined):
        plan = plan_pipeline(ds, recipe_of(_marked(run)))

        assert plan.problems == ()
        assert _cautioned(plan) == [("marked@b", "params.bouts")]
        assert "run_id" not in _param_cautions(plan)[0].message
        assert "is of camera 'a'" in _param_cautions(plan)[0].message


def test_a_bound_referred_step_of_another_camera_is_a_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    ds, variants = marking
    runs = speed_references(ds, variants)
    lined = run_feature(
        ds,
        FramedViewsFeature(params={"views": runs, "reference_camera": "a"}),
    )
    assert lined.run_id is not None
    literal: JsonValue = {camera: dict(run) for camera, run in runs.items()}
    recipe = recipe_of(_framed("a", literal), _marked({"step": "lined"}))
    bind = {"lined": BoundRef(feature=lined.feature, run_id=lined.run_id)}

    plan = plan_pipeline(ds, recipe, bind=bind)

    assert _cautioned(plan) == [("marked@b", "params.bouts")]


@pytest.mark.parametrize(("referred", "cautioned"), [("a", False), ("b", True)])
def test_inputs_on_lined_up_rows_judge_a_referred_table_of_one_camera(
    marking: tuple[Dataset, dict[str, str]], referred: str, cautioned: bool
) -> None:
    ds, variants = marking
    run: JsonValue = dict[str, JsonValue](speed_references(ds, variants)[referred])
    recipe = recipe_of(SPEED, _framed("a"), _marked(run, inputs="lined"))

    plan = plan_pipeline(ds, recipe)

    expected = [("marked", "params.bouts")] if cautioned else []
    assert _cautioned(plan) == expected


@pytest.mark.parametrize("unrecorded", ["referred", "inputs"])
def test_a_side_without_a_camera_is_no_caution(
    marking: tuple[Dataset, dict[str, str]], unrecorded: str
) -> None:
    """A views step that records no frame camera has none to compare."""
    ds, variants = marking
    lined = views_step({"step": "speed-angvel", "cameras": "all"})
    run: JsonValue = dict[str, JsonValue](speed_references(ds, variants)["a"])
    marked = (
        _marked({"step": "lined"})
        if unrecorded == "referred"
        else _marked(run, inputs="lined")
    )

    assert _cautioned(plan_pipeline(ds, recipe_of(SPEED, lined, marked))) == []


def test_inputs_of_unknown_camera_are_no_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    """Tracks that name no camera have none to compare with the referred table's."""
    ds, variants = marking
    unnamed = camera_variant(ds, "", S1)
    run: JsonValue = dict[str, JsonValue](speed_references(ds, variants)["a"])

    plan = plan_pipeline(ds, recipe_of(_marked(run)), tracks_run_id=unnamed)

    assert plan.problems == ()
    assert _cautioned(plan) == []


def test_a_referred_run_that_the_dataset_lacks_is_no_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    ds, _ = marking
    absent: JsonValue = {"feature": "speed-angvel__from__tracks", "run_id": "nope"}

    plan = plan_pipeline(ds, recipe_of(_marked(absent)), refuse=False)

    assert [found.where for found in plan.problems] == ["params.bouts"] * 2
    assert _cautioned(plan) == []


def test_a_model_reference_is_no_caution(
    marking: tuple[Dataset, dict[str, str]],
) -> None:
    """A fit of one camera may be applied to another, which looks up no frame."""
    ds, _ = marking
    _ = define_feature(ds, APPLYING_NAME, APPLYING_SOURCE)
    fit: Mapping[str, JsonValue] = {
        "id": "fit",
        "type": "feature",
        "feature": f"def:{APPLYING_NAME}",
        "inputs": ["tracks"],
        "tracks": {"step": "ta"},
    }
    apply: Mapping[str, JsonValue] = {
        "id": "apply",
        "type": "feature",
        "feature": f"def:{APPLYING_NAME}",
        "inputs": ["tracks"],
        "params": {"model": {"step": "fit"}},
    }

    with definition_scope(ds, load=True):
        plan = plan_pipeline(ds, recipe_of(TREX_OF_A, fit, apply))

    assert plan.problems == ()
    assert _cautioned(plan) == []


def test_each_step_and_field_is_cautioned_once_in_the_order_of_the_plan(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _tracked(ds, S1, S3)
    _ = define_feature(ds, IN_BOUT_NAME, OPTIONAL_IN_BOUT_SOURCE)
    recipe = recipe_of(
        SPEED,
        _framed("a"),
        _marked({"step": "lined"}, step_id="second"),
        _marked({"step": "lined"}, step_id="first"),
    )

    with registered_features(FramedViewsFeature), definition_scope(ds, load=True):
        plan = plan_pipeline(ds, recipe)

    assert _cautioned(plan) == [
        ("second@b", "params.bouts"),
        ("first@b", "params.bouts"),
    ]
    message = _param_cautions(plan)[0].message
    assert "train:s1" in message
    assert "train:s3" in message


def test_an_entry_that_a_joined_step_covers_without_its_tracks_is_a_problem(
    tmp_path: Path,
) -> None:
    """``above@b`` covers ``s3``, which the graph tracks from ``b`` for it."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    _ = _posed(ds, S1)
    _ = _posed(ds, S3, cameras="a")
    recipe = recipe_of(TREX_STEP, {**ABOVE, "tracks": {"step": "trex"}}, BELOW)

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert problem_places(plan) == [("below@b", "tracks")]
    assert "camera 'b' of train:s3" in plan.problems[0].message
    only = {"below": Scope(entries=[S1])}
    assert plan_pipeline(ds, recipe, step_scopes=only).problems == ()
    above = {"above": Scope(entries=[S1])}
    without = plan_pipeline(ds, recipe, step_scopes=above, refuse=False)
    assert problem_places(without) == [("below@a", "inputs[1]")]


# --- The entries that a step covers ----------------------------------------------


@pytest.fixture
def parted(tmp_path: Path) -> Dataset:
    """``s1`` tracked from two cameras, ``s2`` and ``s3`` of one with two variants."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["c"]})
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S2)
    _ = _of_another_recipe(ds, S3)
    return ds


@pytest.mark.parametrize(
    ("scoped", "quarantined", "planned"),
    [
        (None, (), False),
        ((S1,), (), True),
        ((S1, S2), (), True),
        ((S1, S3), (), True),
        ((S2, S3), (), False),
        (None, (S3,), True),
        (None, (S2, S3), True),
        (None, (S1,), False),
        ((S1, S3), (S3,), True),
    ],
)
def test_a_plan_without_a_problem_is_not_refused(
    parted: Dataset,
    scoped: tuple[Entry, ...] | None,
    quarantined: tuple[Entry, ...],
    planned: bool,
) -> None:
    scopes = {} if scoped is None else {"speed-angvel": Scope(entries=list(scoped))}

    plan = plan_pipeline(
        parted, RECIPE, step_scopes=scopes, quarantined=quarantined, refuse=False
    )

    assert (plan.problems == ()) is planned
    if planned:
        again = plan_pipeline(
            parted, RECIPE, step_scopes=scopes, quarantined=quarantined
        )
        assert _run_ids(again) == _run_ids(plan)
        request = _recorded(plan)
        ran = plan_pipeline(parted, RECIPE, request=request, quarantined=quarantined)
        assert _run_ids(ran) == _run_ids(plan)
    else:
        _ = _refused_under(parted, scopes, quarantined)


def _refused_under(
    ds: Dataset, scopes: Mapping[str, Scope], quarantined: Iterable[Entry]
) -> StepRefused:
    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(ds, RECIPE, step_scopes=scopes, quarantined=quarantined)
    assert raised.value.reason == "variant_ambiguous"
    return raised.value


def test_a_quarantine_after_the_submission_keeps_the_variant(tmp_path: Path) -> None:
    """``s4`` holds no tracks, and is all that the quarantine leaves the bare step."""
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["c"], S4: ["c"]}
    )
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S2, S3)
    entries = Scope(entries=[S1, S2, S3, S4])
    submitted = plan_pipeline(ds, RECIPE, scope=entries)
    request = _recorded(submitted).model_copy(update={"scope": entries})

    for quarantined in ([S2], [S2, S3], [S1]):
        plan = plan_pipeline(ds, RECIPE, request=request, quarantined=quarantined)
        assert _variants(plan) == _variants(submitted)
        for name, run_id in _run_ids(plan).items():
            assert run_id == _run_ids(submitted)[name] or plan.step(name).emptied

    # A second variant of a quarantined entry changes nothing. Where every entry that
    # is left holds it, no table shows which one the request was planned with.
    _ = _of_another_recipe(ds, S3)
    plan = plan_pipeline(ds, RECIPE, request=request, quarantined=[S3])
    assert _run_ids(plan) == _run_ids(submitted)
    assert _refused(ds, request).step_id == "speed-angvel"


def test_a_variant_that_the_recorded_entries_do_not_share_is_refused(
    parted: Dataset,
) -> None:
    """Were ``s2`` left out, the variant of ``s3`` would name another run."""
    request = _request(
        {"speed-angvel": [S2, S3], "speed-angvel@a": [S1], "speed-angvel@b": [S1]}
    )

    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(parted, RECIPE, request=request, quarantined=[S2])

    assert raised.value.reason == "variant_ambiguous"


def test_a_step_that_reads_an_emptied_step_is_emptied_in_a_recorded_request(
    mixed: Dataset,
) -> None:
    _ = _tracked(mixed, S1)
    _ = trex_step_variant(mixed, S2)
    submitted = plan_pipeline(mixed, CHAIN, quarantined=[S2])
    emptied = {"speed-angvel", "extract-templates"}
    assert emptied_steps(submitted) == emptied
    request = _recorded(submitted)

    for quarantined in ([S2], []):
        plan = plan_pipeline(mixed, CHAIN, request=request, quarantined=quarantined)
        assert emptied_steps(plan) == emptied
        assert _run_ids(plan) == _run_ids(submitted)


# --- A scope without the entry that offers a choice ------------------------------


@pytest.mark.parametrize(
    ("scope", "step_id"),
    [
        (Scope(entries=[S2]), "speed-angvel"),
        (Scope(entries=[S3]), "speed-angvel@a"),
        (Scope(entries=[(*S3, "a")]), "speed-angvel@a"),
    ],
    ids=["one-camera", "two-cameras", "named-camera"],
)
def test_a_scope_gives_the_runs_of_the_whole_plan(
    tmp_path: Path, scope: Scope, step_id: str
) -> None:
    """An unpinned read is over ``s1`` too, which holds the tracks of two cameras."""
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]}
    )
    _ = _tracked(ds, S1)
    _ = trex_step_variant(ds, S2)
    _ = trex_step_variant(ds, S3, camera="a")
    whole = plan_pipeline(ds, CHAIN)

    plan = plan_pipeline(ds, RECIPE, scope=scope)

    assert _run_ids(plan) == {step_id: whole.step(step_id).run_id}
    assert plan.scope == {S2 if step_id == "speed-angvel" else S3}
    request = _recorded(plan).model_copy(update={"scope": scope})
    recorded = plan_pipeline(ds, RECIPE, request=request)
    assert _run_ids(recorded) == _run_ids(plan)


def test_a_step_submitted_with_no_choice_is_refused_once_there_is_one(
    mixed: Dataset,
) -> None:
    """Its run id names every variant of the index, which no pin repeats."""
    _ = _tracked(mixed, S1, cameras="a")
    _ = trex_step_variant(mixed, S2)
    scope = Scope(entries=[S2])
    submitted = plan_pipeline(mixed, RECIPE, scope=scope)
    assert _variants(submitted) == {"speed-angvel": None}
    assert submitted.camera_targets == {}
    request = _recorded(submitted).model_copy(update={"scope": scope})
    _ = _tracked(mixed, S1, cameras="b")

    _ = _refused(mixed, request)


def test_a_scope_beside_a_choice_of_one_camera_is_refused(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"], S2: ["c"]})
    _ = trex_step_variant(ds, S1, S2)
    _ = _of_another_recipe(ds, S1)

    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(ds, RECIPE, scope=Scope(entries=[S2]))

    assert raised.value.reason == "variant_ambiguous"


# --- The checks before a step runs -----------------------------------------------


def test_the_preflight_leaves_out_a_step_that_a_plan_pins_to_a_variant(
    two_cameras: Dataset,
) -> None:
    variants = _tracked(two_cameras, S1)
    graph = recipe_of(*({**SPEED, "id": name} for name in ("one", "two")))
    pinned = {"one": variants["a"]}

    refuse_mixed_schemas(
        two_cameras, "one", recipe=graph, only="one", pinned_variants=pinned
    )
    with pytest.raises(StepRefused):
        refuse_mixed_schemas(
            two_cameras, "two", recipe=graph, only="two", pinned_variants=pinned
        )


def test_tables_of_another_family_beside_the_cameras_are_not_read(
    mixed: Dataset,
) -> None:
    """``s2`` holds a family that the per-camera steps do not read."""
    _ = _tracked(mixed, S1)
    _ = add_recorded_variant(mixed, "trex", S2, std_format="mosaic_v1")

    plan = plan_pipeline(mixed, RECIPE)

    assert _ids(plan) == ("speed-angvel", *PER_CAMERA)


def test_a_pinned_variant_of_two_families_is_refused(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S3: ["a", "b"]})
    variants = _tracked(ds, S1)
    add_tracks_table(
        ds, variants["a"], track_table(*S3), camera="a", std_format="mosaic_v1"
    )

    with pytest.raises(StepRefused) as raised:
        _ = plan_pipeline(ds, RECIPE)

    assert raised.value.reason == "schema_family_mismatch"
    assert raised.value.step_id == "speed-angvel@a"


# --- Cameras without tracks ------------------------------------------------------


def _untracked_cautions(
    ds: Dataset, recipe: Recipe = RECIPE, scope: Scope | None = None
) -> list[str]:
    plan = plan_pipeline(ds, recipe, scope=scope, refuse=False)
    return [
        caution.message
        for caution in plan_wire(plan).cautions
        if "untracked_cameras" in caution.message
    ]


def test_a_plan_of_the_dataset_counts_the_entries_with_an_untracked_camera(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds",
        {S1: ["a", "b"], S2: ["a", "b", "c"], S3: ["a", "b"]},
    )
    _ = _tracked(ds, S1, S2, S3)

    assert _untracked_cautions(ds) == [
        "1 entry has no tracker or inference tracks of one or more of its cameras. "
        "`mosaic inventory --json` lists them in untracked_cameras"
    ]
    assert inventory(ds).untracked_cameras == {(*S2, "c")}
    assert _untracked_cautions(ds, scope=Scope(entries=[S1, S2])) == []


def test_several_entries_with_an_untracked_camera_are_counted_once_each(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["a", "b", "c"], S3: ["a", "b"]}
    )
    _ = trex_step_variant(ds, S1, S2, S3, camera="a")
    _ = trex_step_variant(ds, S1, camera="b")

    [caution] = _untracked_cautions(ds)

    assert caution.startswith("2 entries have no tracker or inference tracks of one")


@pytest.mark.parametrize("listed", [["a", "b"], ["a"]], ids=["tracked", "one camera"])
def test_a_plan_without_an_untracked_camera_has_no_such_caution(
    tmp_path: Path, listed: list[str]
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: listed})
    _ = _tracked(ds, S1, cameras="".join(listed))

    assert _untracked_cautions(ds) == []


def test_a_camera_that_the_plan_tracks_is_not_cautioned(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    _ = _tracked(ds, S1, cameras="a")
    speed: Mapping[str, JsonValue] = {**SPEED, "tracks": {"step": "trex"}}
    of_a = {**TREX_STEP, "params": {**TREX_STEP_PARAMS, "camera": "a"}}

    assert _untracked_cautions(ds, recipe_of(TREX_STEP, speed)) == []
    assert len(_untracked_cautions(ds, recipe_of(of_a, speed))) == 1


def test_a_plan_that_reads_no_tracks_has_no_such_caution(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})
    _ = _tracked(ds, S1, cameras="a")
    of_a = {**TREX_STEP, "params": {**TREX_STEP_PARAMS, "camera": "a"}}

    assert _untracked_cautions(ds, recipe_of(of_a)) == []
