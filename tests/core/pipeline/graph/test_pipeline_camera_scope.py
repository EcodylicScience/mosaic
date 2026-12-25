"""A recipe scope that names cameras narrows the per-camera steps to them.

Each step that reads media is planned for the cameras that the scope names of its
entries, and the entries of each step are those whose camera it names. An op that reads
the camera of a scope is handed the named cameras, and every other op the entries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    PlanChanged,
    RecipeRefused,
    Request,
    load_request,
    plan_fingerprint,
    plan_pipeline,
    request_path,
    save_request,
    submit_request,
)
from mosaic.core.pipeline.graph import serialize
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    TREX_STEP_PARAMS,
    MediaClip,
    calms21_dataset,
    camera_clips,
    dataset_of_cameras,
    make_dataset,
    problem_places,
    recipe_of,
    run_chain_of_camera,
    step_targets,
    write_media_index,
)

register_ops()

S1: Final = ("train", "s1")
S2: Final = ("train", "s2")
S3: Final = ("train", "s3")
ONLY_A: Final = Scope(entries=[("train", "s1", "a")])
ONLY_B: Final = Scope(entries=[("train", "s1", "b")])
EXPORT: Final[dict[str, JsonValue]] = {
    "id": "export",
    "type": "op",
    "kind": "export-store",
}
CHAIN: Final = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP)
CHAIN_OF_A: Final = ("trex@a", "speed-angvel@a")

SPEED: Final[dict[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}


def _ids(plan: Plan) -> tuple[str, ...]:
    return tuple(planned.step_id for planned in plan.steps)


@pytest.fixture
def two_cameras(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``."""
    return dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"]})


def test_a_camera_scope_plans_only_the_cameras_it_names(
    two_cameras: Dataset,
) -> None:
    plan = plan_pipeline(two_cameras, CHAIN, scope=ONLY_A)

    assert _ids(plan) == CHAIN_OF_A
    assert set(step_targets(plan).values()) == {frozenset({S1})}
    assert plan.problems == ()


def test_the_scope_of_a_request_narrows_as_scope_does(two_cameras: Dataset) -> None:
    request = Request(request_id="r", recipe_digest="d", scope=ONLY_A)

    plan = plan_pipeline(two_cameras, CHAIN, request=request)

    assert _ids(plan) == CHAIN_OF_A


def test_a_submitted_camera_scope_is_recorded_on_the_request(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a"]})

    submitted = submit_request(ds, CHAIN, scope=ONLY_A)

    assert request_path(ds.base_dir, submitted.request.request_id).is_file()
    assert submitted.request.scope == ONLY_A


def test_a_scope_naming_the_entry_plans_each_of_its_cameras(
    two_cameras: Dataset,
) -> None:
    plan = plan_pipeline(two_cameras, CHAIN, scope=Scope(entries=[S1]))

    assert _ids(plan) == ("trex@a", "trex@b", "speed-angvel@a", "speed-angvel@b")


def test_each_camera_covers_the_entries_that_the_scope_names_it_of(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(
        tmp_path / "ds", {S1: ["a", "b"], S2: ["c"], S3: ["a", "b"]}
    )
    scope = Scope(
        entries=[("train", "s1", "a"), ("train", "s2", "c"), ("train", "s3", "b")]
    )

    plan = plan_pipeline(ds, recipe_of(TREX_STEP), scope=scope)

    assert plan.problems == ()
    assert step_targets(plan) == {
        "trex": frozenset({S2}),
        "trex@a": frozenset({S1}),
        "trex@b": frozenset({S3}),
    }


@pytest.mark.parametrize(
    ("cameras", "listed"),
    [(["a", "b"], "'a' and 'b'"), (["a"], "'a'")],
)
def test_a_camera_that_the_entry_does_not_list_is_a_problem_of_the_scope(
    tmp_path: Path, cameras: list[str], listed: str
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: cameras})
    scope = Scope(entries=[("train", "s1", "z")])

    plan = plan_pipeline(ds, CHAIN, scope=scope, refuse=False)

    assert problem_places(plan) == [("", "scope")]
    message = plan.problems[0].message
    assert "'z'" in message
    assert "train:s1" in message
    assert listed in message
    with pytest.raises(RecipeRefused, match="'z'"):
        _ = plan_pipeline(ds, CHAIN, scope=scope)


def test_a_camera_of_an_entry_without_media_is_a_problem(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)
    _ = ds.convert_all_tracks(group_from="filename")
    scope = Scope(entries=[("train", "a/s1", "a")])

    plan = plan_pipeline(ds, recipe_of(SPEED), scope=scope, refuse=False)

    assert problem_places(plan) == [("", "scope")]
    assert "no camera" in plan.problems[0].message


@pytest.fixture
def stores(tmp_path: Path) -> Dataset:
    """``s1`` of the cameras ``a`` and ``b``, each an imgstore."""
    ds = make_dataset(tmp_path / "stores")
    write_media_index(ds, camera_clips(("train", "s1", ["a", "b"])))
    index = ds.get_root(ds.resolve_media_root()) / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows["media_type"] = "imgstore"
    rows.to_csv(index, index=False)
    return ds


def test_an_op_that_reads_the_camera_is_handed_the_named_ones(
    stores: Dataset,
) -> None:
    recipe = recipe_of(
        EXPORT,
        {
            "id": "transcode",
            "type": "op",
            "kind": "transcode",
            "params": {"target": "playback"},
        },
    )

    plan = plan_pipeline(stores, recipe, scope=ONLY_A)

    assert plan.step("export").spec.entries == ONLY_A
    assert plan.step("transcode").spec.entries == Scope(entries=[S1])


def test_the_fingerprint_names_the_cameras_that_a_step_is_handed(
    stores: Dataset,
) -> None:
    fingerprints = [
        plan_fingerprint(plan_pipeline(stores, recipe_of(EXPORT), scope=scope))
        for scope in (ONLY_A, ONLY_B, Scope(entries=[S1]))
    ]

    assert len(set(fingerprints)) == 3


def test_a_fingerprint_without_named_cameras_has_no_camera_term(
    stores: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document without the term digests as it did before the term existed."""
    documents: list[str] = []

    def record(document: object) -> str:
        documents.append(json.dumps(document))
        return "digest"

    monkeypatch.setattr(serialize, "document_digest", record)

    _ = plan_fingerprint(
        plan_pipeline(stores, recipe_of(EXPORT), scope=Scope(entries=[S1]))
    )
    _ = plan_fingerprint(plan_pipeline(stores, recipe_of(EXPORT), scope=ONLY_A))

    assert ['"cameras"' in document for document in documents] == [False, True]


def test_a_submission_of_another_camera_than_reviewed_is_refused(
    stores: Dataset,
) -> None:
    reviewed = plan_fingerprint(plan_pipeline(stores, recipe_of(EXPORT), scope=ONLY_A))

    with pytest.raises(PlanChanged):
        _ = submit_request(
            stores, recipe_of(EXPORT), scope=ONLY_B, expect_plan=reviewed
        )

    _ = submit_request(stores, recipe_of(EXPORT), scope=ONLY_A, expect_plan=reviewed)


def _camera_step(camera: str) -> dict[str, JsonValue]:
    return {**TREX_STEP, "params": {**TREX_STEP_PARAMS, "camera": camera}}


def test_a_step_naming_a_camera_the_scope_leaves_out_is_a_problem(
    two_cameras: Dataset,
) -> None:
    recipe = recipe_of(_camera_step("b"), SPEED_OF_TREX_STEP)

    plan = plan_pipeline(two_cameras, recipe, scope=ONLY_A, refuse=False)

    assert problem_places(plan) == [("trex", "params.camera")]
    message = plan.problems[0].message
    assert "reads camera 'b'" in message
    assert "camera 'a' of train:s1" in message
    assert step_targets(plan)["trex"] == {S1}
    with pytest.raises(RecipeRefused, match="reads camera 'b'"):
        _ = plan_pipeline(two_cameras, recipe, scope=ONLY_A)


@pytest.mark.parametrize("scope", [ONLY_B, Scope(entries=[S1])])
def test_a_step_naming_a_camera_the_scope_covers_is_no_problem(
    two_cameras: Dataset, scope: Scope
) -> None:
    plan = plan_pipeline(two_cameras, recipe_of(_camera_step("b")), scope=scope)

    assert plan.problems == ()


def test_a_step_scope_that_leaves_the_entry_out_leaves_its_camera_alone(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["a", "b"]})
    scope = Scope(entries=[("train", "s1", "a"), ("train", "s2", "b")])

    plan = plan_pipeline(
        ds,
        recipe_of(_camera_step("b")),
        scope=scope,
        step_scopes={"trex": Scope(entries=[S2])},
    )

    assert plan.problems == ()


def test_a_step_that_no_step_reads_may_name_a_camera_the_scope_leaves_out(
    two_cameras: Dataset,
) -> None:
    """The bound speed reads camera ``a``, so the tracking of ``b`` never runs."""
    ran = run_chain_of_camera(two_cameras, S1, camera="a").step("speed-angvel")
    assert ran.run_id is not None
    recipe = recipe_of(_camera_step("b"), SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)

    plan = plan_pipeline(
        two_cameras,
        recipe,
        scope=ONLY_A,
        bind={"speed-angvel": BoundRef(feature=ran.storage_name, run_id=ran.run_id)},
    )

    assert plan.step("trex").unread
    assert plan.problems == ()


def test_the_remedies_of_a_camera_the_scope_leaves_out_can_be_followed(
    tmp_path: Path,
) -> None:
    """``s2`` has no camera ``b`` that a scope could name."""
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["a", "b"], S2: ["a", "c"]})
    recipe = recipe_of(_camera_step("b"))
    both = Scope(entries=[("train", "s1", "a"), ("train", "s2", "a")])

    (listed,) = plan_pipeline(ds, recipe, scope=ONLY_A, refuse=False).problems
    (unlisted,) = plan_pipeline(ds, recipe, scope=both, refuse=False).problems

    assert "Name camera 'b' in the scope" in listed.message
    assert "Name camera 'b'" not in unlisted.message
    for problem in (listed, unlisted):
        assert "step scope without" in problem.message


def test_a_step_camera_beside_a_named_camera_without_a_name(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["b", ""]})
    scope = Scope(entries=[("train", "s1", "")])

    plan = plan_pipeline(ds, recipe_of(_camera_step("b")), scope=scope, refuse=False)

    (problem,) = plan.problems
    assert "a camera without a name of train:s1" in problem.message
    assert "''" not in problem.message


@pytest.fixture
def beside_unnamed(tmp_path: Path) -> Dataset:
    """``s1`` of the camera ``a`` and of one without a name."""
    return dataset_of_cameras(tmp_path / "ds", {S1: ["a", ""]})


def test_a_scope_naming_only_the_named_camera_plans_beside_an_unnamed_one(
    beside_unnamed: Dataset,
) -> None:
    plan = plan_pipeline(beside_unnamed, recipe_of(TREX_STEP), scope=ONLY_A)

    assert _ids(plan) == ("trex@a",)


@pytest.mark.parametrize(
    "scope", [Scope(entries=[S1]), Scope(entries=[("train", "s1", "")])]
)
def test_a_scope_asking_for_the_unnamed_camera_is_a_problem(
    beside_unnamed: Dataset, scope: Scope
) -> None:
    plan = plan_pipeline(
        beside_unnamed, recipe_of(TREX_STEP), scope=scope, refuse=False
    )

    assert problem_places(plan) == [("trex", "params.camera")]


def test_the_only_camera_of_an_entry_without_a_name_is_said_to_have_none(
    tmp_path: Path,
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: [""]})

    plan = plan_pipeline(ds, recipe_of(TREX_STEP), scope=ONLY_A, refuse=False)

    assert problem_places(plan) == [("", "scope")]
    assert "one camera without a name" in plan.problems[0].message
    assert "''" not in plan.problems[0].message


def test_a_camera_of_a_nameless_entry_cannot_be_named(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(sequence="", camera="a", filename="x.mp4"),
            MediaClip(sequence="", camera="b", filename="y.mp4"),
        ],
    )

    plan = plan_pipeline(
        ds,
        recipe_of(TREX_STEP),
        scope=Scope(entries=[("", "x", "a")]),
        refuse=False,
    )

    assert problem_places(plan) == [("", "scope")]
    message = plan.problems[0].message
    assert "has no name in the media index" in message
    assert "cannot be named in a scope" in message


def test_a_conversion_under_a_camera_scope_is_handed_entries(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)
    write_media_index(
        ds,
        [
            MediaClip(group="train", sequence="a/s1", camera=name, filename=name)
            for name in ("a", "b")
        ],
    )
    recipe = recipe_of(
        {
            "id": "convert",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": "calms21_npy", "group_from": "filename"},
        },
        {**SPEED, "tracks": {"step": "convert"}},
    )

    plan = plan_pipeline(ds, recipe, scope=Scope(entries=[("train", "a/s1", "a")]))

    assert plan.problems == ()
    assert not plan.step("convert").spec.entries.addresses_cameras


def test_a_saved_request_of_bare_steps_is_not_narrowed_by_its_cameras(
    two_cameras: Dataset,
) -> None:
    """A request with bare step ids records no expansion to narrow."""
    saved = Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ",
        recipe_digest="0" * 16,
        scope=ONLY_A,
        step_executions={
            "trex": "01HZZZZZZZZZZZZZZZZZZZZZ00",
            "speed-angvel": "01HZZZZZZZZZZZZZZZZZZZZZ01",
        },
    )
    _ = save_request(two_cameras.base_dir, saved)

    plan = plan_pipeline(
        two_cameras,
        CHAIN,
        request=load_request(two_cameras.base_dir, saved.request_id),
    )

    assert _ids(plan) == ("trex", "speed-angvel")
    assert set(step_targets(plan).values()) == {frozenset({S1})}
    assert plan.problems == ()
