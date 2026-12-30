"""The per-camera steps of a recipe, and the entries of each.

A step that reads media with no camera set is planned as one step per camera of the
entries of several cameras, ``<step>@<camera>``, beside the step itself for the entries
of one camera. The steps that read it follow, camera for camera.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.graph import Recipe, Request, declaration_catalog
from mosaic.core.pipeline.graph.cameras import (
    CameraExpansion,
    RecordedExpansionUnreadable,
    camera_expansion,
    entries_to_track_again,
    expand_cameras,
    expansion_targets,
    media_steps,
    recorded_expansion,
    unread_camera_problems,
    unknown_camera_in_scope,
)
from mosaic.core.pipeline.graph.model import references_of
from mosaic.core.pipeline.graph.scope import intended_scope
from mosaic.core.pipeline.graph.store import load_request, save_request
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.scope import Scope
from tests.helpers import (
    MediaClip,
    PreCameraEntry,
    add_recorded_variant,
    make_dataset,
    write_cameras,
    write_h264_mp4,
    write_media_index,
    write_pre_camera_variant,
)

type _Document = dict[str, object]

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
S3: Final = ("g", "s3")

TREX: Final[_Document] = {"id": "trex", "type": "op", "kind": "trex"}
SPEED: Final[_Document] = {
    "id": "speed-angvel",
    "type": "feature",
    "feature": "speed-angvel",
    "tracks": {"step": "trex"},
}
CHAIN_IDS: Final = ("trex@a", "trex@b", "speed-angvel@a", "speed-angvel@b")


def _recipe(*steps: _Document) -> Recipe:
    return Recipe.model_validate({"steps": list(steps)})


def _dataset(base: Path, cameras: Mapping[Entry, Sequence[str]]) -> Dataset:
    ds = make_dataset(base)
    write_cameras(ds, cameras)
    return ds


def _target(
    ds: Dataset, recipe: Recipe, scope: Scope | None = None
) -> frozenset[Entry]:
    """The entries a plan of *recipe* intends, as the planner reads them."""
    intended = intended_scope(ds, recipe, scope, produces_tracks=["trex"])
    return frozenset(intended.entries)


def _expansion(
    ds: Dataset, recipe: Recipe, target: frozenset[Entry] | None = None
) -> CameraExpansion:
    covered = _target(ds, recipe) if target is None else target
    return camera_expansion(
        recipe, indexed_cameras(ds), catalog=declaration_catalog(), target=covered
    )


def _expand(
    recipe: Recipe,
    cameras: Mapping[str, tuple[str, ...]],
    bare_kept: Collection[str] = (),
) -> CameraExpansion:
    return expand_cameras(
        recipe, cameras, catalog=declaration_catalog(), bare_kept=bare_kept
    )


def _recorded(
    recipe: Recipe,
    step_ids: Collection[str],
    camera_targets: Mapping[str, Iterable[Entry]],
) -> CameraExpansion:
    return recorded_expansion(
        recipe,
        step_ids,
        catalog=declaration_catalog(),
        camera_targets=camera_targets,
    )


def _targets(
    ds: Dataset,
    expansion: CameraExpansion,
    target: Iterable[Entry],
    track_again: Iterable[Entry] = (),
) -> dict[str, frozenset[Entry]]:
    return expansion_targets(
        expansion,
        frozenset(target),
        indexed_cameras(ds),
        track_again=frozenset(track_again),
    )


def _references(expansion: CameraExpansion, step_id: str) -> list[tuple[str, str]]:
    return references_of(expansion.recipe.step(step_id))


# --- The steps -------------------------------------------------------------------


def test_a_tracker_step_is_planned_once_per_camera_in_sorted_order(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {S1: ["b", "a"]})
    recipe = _recipe(TREX)

    expansion = _expansion(ds, recipe)

    assert expansion.recipe.ids == ("trex@a", "trex@b")
    assert [step.params for step in expansion.recipe.steps] == [
        {"camera": "a"},
        {"camera": "b"},
    ]
    assert expansion.cameras == {"trex": ("a", "b")}
    assert expansion.bare_kept == frozenset()
    assert expansion.planned_ids("trex") == ("trex@a", "trex@b")
    assert expansion.problems == ()
    assert recipe == _recipe(TREX)


def test_the_bare_step_keeps_the_entries_of_one_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], S2: ["c"]})
    recipe = _recipe(TREX)

    expansion = _expansion(ds, recipe)

    assert expansion.bare_kept == {"trex"}
    assert expansion.recipe.ids == ("trex", "trex@a", "trex@b")
    assert expansion.recipe.step("trex") == recipe.step("trex")
    assert expansion.planned_ids("trex") == ("trex", "trex@a", "trex@b")
    assert _targets(ds, expansion, _target(ds, recipe)) == {
        "trex": {S2},
        "trex@a": {S1},
        "trex@b": {S1},
    }


def test_an_expansion_covers_the_entries_that_list_its_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], S3: ["b", "c"], S2: ["a"]})
    recipe = _recipe(TREX)

    expansion = _expansion(ds, recipe)

    assert _targets(ds, expansion, _target(ds, recipe)) == {
        "trex": {S2},
        "trex@a": {S1},
        "trex@b": {S1, S3},
        "trex@c": {S3},
    }


def test_entries_of_one_camera_leave_the_recipe_unchanged(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a"], S2: ["b"]})
    recipe = _recipe(TREX, SPEED)

    expansion = _expansion(ds, recipe)

    assert expansion.recipe == recipe
    assert expansion.cameras == {}
    assert expansion.planned_ids("trex") == ("trex",)
    assert _targets(ds, expansion, [S1, S2]) == {
        "trex": {S1, S2},
        "speed-angvel": {S1, S2},
    }


@pytest.mark.parametrize("single", [False, True])
def test_a_step_reading_the_tracks_of_a_tracker_follows_it(
    tmp_path: Path, single: bool
) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], **({S2: ["c"]} if single else {})})
    recipe = _recipe(TREX, SPEED)

    expansion = _expansion(ds, recipe)

    bare = ("trex", "speed-angvel") if single else ()
    assert expansion.bare_kept == set(bare)
    assert expansion.recipe.ids == (
        *bare[:1],
        "trex@a",
        "trex@b",
        *bare[1:],
        "speed-angvel@a",
        "speed-angvel@b",
    )
    assert _references(expansion, "speed-angvel@a") == [("trex@a", "tracks")]
    assert _references(expansion, "speed-angvel@b") == [("trex@b", "tracks")]
    targets = _targets(ds, expansion, _target(ds, recipe))
    assert targets["speed-angvel@a"] == targets["speed-angvel@b"] == {S1}
    if single:
        assert _references(expansion, "speed-angvel") == [("trex", "tracks")]
        assert targets["speed-angvel"] == {S2}


def _two_parents() -> Recipe:
    """A step that merges the speeds of two trackers."""
    return _recipe(
        TREX,
        {"id": "sleap", "type": "op", "kind": "sleap"},
        SPEED,
        {**SPEED, "id": "second", "tracks": {"step": "sleap"}},
        {
            "id": "merged",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "speed-angvel"}, {"step": "second"}],
        },
        {
            "id": "below",
            "type": "feature",
            "feature": "temporal-stack",
            "inputs": [{"step": "merged"}],
        },
    )


def test_a_camera_that_one_parent_lacks_is_a_problem_and_is_not_expanded() -> None:
    expansion = _expand(_two_parents(), {"trex": ("a", "b"), "sleap": ("a",)})

    assert expansion.planned_ids("merged") == ("merged@a",)
    assert expansion.planned_ids("below") == ("below@a",)
    assert _references(expansion, "merged@a") == [
        ("speed-angvel@a", "inputs[0]"),
        ("second@a", "inputs[1]"),
    ]
    (problem,) = expansion.problems
    assert (problem.step, problem.where) == ("merged", "inputs")
    for named in ("'b'", "'speed-angvel'", "'second'"):
        assert named in problem.message


def test_parents_with_no_camera_in_common_leave_no_step_to_plan() -> None:
    expansion = _expand(_two_parents(), {"trex": ("a",), "sleap": ("b",)})

    assert expansion.planned_ids("merged") == expansion.planned_ids("below") == ()
    assert [(found.step, found.where) for found in expansion.problems] == [
        ("merged", "inputs"),
        ("merged", "inputs"),
    ]


def test_a_reader_keeps_its_bare_step_when_every_parent_does() -> None:
    cameras = {"trex": ("a",), "sleap": ("a",)}

    both = _expand(_two_parents(), cameras, {"trex", "sleap"})
    one = _expand(_two_parents(), cameras, {"trex"})

    assert both.planned_ids("merged") == ("merged", "merged@a")
    assert one.planned_ids("speed-angvel") == ("speed-angvel", "speed-angvel@a")
    assert one.planned_ids("merged") == ("merged@a",)


def test_a_tracker_step_that_names_a_camera_is_not_expanded(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"]})
    recipe = _recipe({**TREX, "params": {"camera": "a"}}, SPEED)

    expansion = _expansion(ds, recipe)

    assert media_steps(recipe, declaration_catalog()) == frozenset()
    assert expansion.recipe == recipe
    assert expansion.cameras == {}


@pytest.mark.parametrize("single", [False, True])
def test_an_ordering_edge_names_every_planned_step_and_expands_nothing(
    tmp_path: Path, single: bool
) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], **({S2: ["c"]} if single else {})})
    recipe = _recipe(
        TREX,
        {"id": "convert", "type": "op", "kind": "convert-tracks", "after": ["trex"]},
    )

    expansion = _expansion(ds, recipe)

    assert "convert" not in expansion.cameras
    after = expansion.recipe.step("convert").after
    assert after == [*(["trex"] if single else []), "trex@a", "trex@b"]


def test_a_params_reference_follows_the_step_that_it_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"]})
    recipe = _recipe(
        TREX,
        {
            "id": "resampled",
            "type": "op",
            "kind": "resample-tracks",
            "params": {"target_fps": 10, "source_tracks_run_id": {"step": "trex"}},
        },
    )

    expansion = _expansion(ds, recipe)

    assert expansion.planned_ids("resampled") == ("resampled@a", "resampled@b")
    assert expansion.recipe.step("resampled@b").params == {
        "target_fps": 10,
        "source_tracks_run_id": {"step": "trex@b"},
    }
    assert _targets(ds, expansion, [S1])["resampled@b"] == {S1}


def test_the_two_files_of_a_nameless_entry_are_two_entries(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        [
            MediaClip(sequence="", group="", camera="", filename=f"{stem}.mp4")
            for stem in ("left", "right")
        ],
    )
    recipe = _recipe(TREX)

    target = _target(ds, recipe)

    assert target
    assert _expansion(ds, recipe).recipe == recipe


def test_a_dataset_without_a_media_index_plans_every_step_bare(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    recipe = _recipe(TREX, SPEED)

    expansion = _expansion(ds, recipe, frozenset({S1}))

    assert expansion.recipe == recipe
    assert _targets(ds, expansion, [S1])["trex"] == {S1}


def test_a_request_scope_of_one_camera_entries_expands_nothing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], S2: ["c"]})
    recipe = _recipe(TREX)

    expansion = _expansion(ds, recipe, _target(ds, recipe, Scope(entries=[S2])))

    assert expansion.recipe == recipe


# --- A tracker step that reads an expanded step ----------------------------------

SECOND: Final[_Document] = {
    "id": "second",
    "type": "op",
    "kind": "sleap",
    "params": {"model_paths": {"step": "trex"}},
}


def _second(camera: str = "") -> _Document:
    """A second tracker, which reads the first through its params."""
    if not camera:
        return SECOND
    return {**SECOND, "params": {"model_paths": {"step": "trex"}, "camera": camera}}


def test_a_tracker_step_that_reads_another_expands_over_its_own_entries() -> None:
    expansion = _expand(
        _recipe(TREX, _second()), {"trex": ("a", "b"), "second": ("a", "b")}
    )

    assert expansion.own_cameras == {"trex", "second"}
    assert expansion.planned_ids("second") == ("second@a", "second@b")
    assert expansion.recipe.step("second@b").params == {
        "model_paths": {"step": "trex@b"},
        "camera": "b",
    }


def test_a_tracker_step_that_reads_another_has_its_own_target() -> None:
    recorded = _recorded(
        _recipe(TREX, _second()),
        ["trex@a", "second@a"],
        {"trex@a": [S1], "second@a": [S1, S2]},
    )

    targets = expansion_targets(
        recorded, frozenset({S1, S2}), {}, track_again=frozenset()
    )

    assert targets == {"trex@a": {S1}, "second@a": {S1, S2}}


@pytest.mark.parametrize(
    ("bare_kept", "planned"),
    [
        (["trex", "second"], ("second", "second@a")),
        (["trex"], ("second@a",)),
        (["second"], ("second@a",)),
    ],
)
def test_a_tracker_step_that_reads_another_keeps_its_bare_step_when_both_do(
    bare_kept: list[str], planned: tuple[str, ...]
) -> None:
    expansion = _expand(
        _recipe(TREX, _second()), {"trex": ("a",), "second": ("a",)}, bare_kept
    )

    assert expansion.planned_ids("second") == planned


def test_a_camera_of_its_own_entries_that_the_step_it_reads_lacks_is_a_problem() -> (
    None
):
    expansion = _expand(
        _recipe(TREX, _second()), {"trex": ("a",), "second": ("a", "b")}
    )

    assert expansion.planned_ids("second") == ("second@a",)
    (problem,) = expansion.problems
    assert (problem.step, problem.where) == ("second", "params.model_paths")
    assert "camera 'b'" in problem.message
    assert "step 'trex' does not" in problem.message


def test_a_named_camera_is_the_one_camera_that_the_step_expands_over() -> None:
    expansion = _expand(_recipe(TREX, _second("a")), {"trex": ("a", "b")})

    assert expansion.planned_ids("second") == ("second@a",)
    assert _references(expansion, "second@a") == [("trex@a", "params.model_paths")]
    (problem,) = expansion.problems
    assert (problem.step, problem.where) == ("second", "params.camera")
    for named in (
        "camera 'b'",
        "leave camera unset on step 'second'",
        "set camera to 'a' on step 'trex'",
    ):
        assert named in problem.message


def test_the_way_out_names_the_step_that_takes_a_camera() -> None:
    """``speed-angvel`` runs per camera because ``trex`` does, and takes none."""
    second = {
        **SECOND,
        "params": {"model_paths": {"step": "speed-angvel"}, "camera": "a"},
    }

    expansion = _expand(_recipe(TREX, SPEED, second), {"trex": ("a", "b")})

    (problem,) = expansion.problems
    assert "set camera to 'a' on step 'trex'" in problem.message


def test_a_named_camera_that_the_step_it_reads_alone_has_is_no_problem() -> None:
    expansion = _expand(_recipe(TREX, _second("a")), {"trex": ("a",)})

    assert expansion.planned_ids("second") == ("second@a",)
    assert expansion.problems == ()


def test_a_named_camera_that_no_step_it_reads_has_is_a_problem() -> None:
    expansion = _expand(_recipe(TREX, _second("z")), {"trex": ("a", "b")})

    assert expansion.planned_ids("second") == ()
    (problem,) = expansion.problems
    assert (problem.step, problem.where) == ("second", "params.camera")
    assert "names camera 'z'" in problem.message
    assert "step 'trex' runs for 'a' and 'b'" in problem.message
    assert "set camera to" not in problem.message


def test_the_other_cameras_of_the_steps_it_reads_are_one_problem() -> None:
    expansion = _expand(_recipe(TREX, _second("a")), {"trex": ("a", "b", "c")})

    assert expansion.planned_ids("second") == ("second@a",)
    (problem,) = expansion.problems
    assert "cameras 'b' and 'c'" in problem.message
    assert problem.message.count("set camera to 'a' on step 'trex'") == 1


def test_a_kept_bare_step_keeps_the_camera_that_it_names() -> None:
    expansion = _expand(_recipe(TREX, _second("a")), {"trex": ("a",)}, ["trex"])

    assert expansion.planned_ids("second") == ("second", "second@a")
    assert expansion.recipe.step("second").params == {
        "model_paths": {"step": "trex"},
        "camera": "a",
    }


def test_a_step_with_a_camera_problem_gets_no_second_one_from_the_scope() -> None:
    expansion = _expand(_recipe(TREX, _second("a")), {"trex": ("a", "b")})

    def problems(reported: Collection[str]) -> list[str]:
        found = unread_camera_problems(
            expansion.recipe,
            {S1: frozenset({"c"})},
            {planned_id: frozenset({S1}) for planned_id in expansion.recipe.ids},
            {S1: ("a", "b", "c")},
            catalog=declaration_catalog(),
            reported=reported,
            recipe_scoped=(),
        )
        return [problem.step for problem in found]

    assert problems(()) == ["trex@a", "trex@b", "second@a"]
    assert problems({"second"}) == ["trex@a", "trex@b"]


# --- A camera without a name -----------------------------------------------------


def test_a_camera_without_a_name_is_a_problem_and_gets_no_step(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["", "a"], S2: ["a", "b"]})
    recipe = _recipe(TREX, SPEED)
    target = _target(ds, recipe)

    expansion = _expansion(ds, recipe)
    targets = _targets(ds, expansion, target)

    assert expansion.recipe.ids == CHAIN_IDS
    assert targets["trex@a"] == {S1, S2}
    (problem,) = expansion.problems
    assert (problem.step, problem.where) == ("trex", "params.camera")
    assert "in the media index: g:s1. " in problem.message
    assert "scope without these entries" in problem.message
    assert _expansion(ds, recipe, frozenset({S2})).problems == ()
    assert "write_media_index" in problem.message
    recorded = _recorded(
        recipe,
        expansion.recipe.ids,
        {name: sorted(targets[name]) for name in ("trex@a", "trex@b")},
    )
    assert recorded.recipe == expansion.recipe
    assert _targets(ds, recorded, target) == targets


def test_only_an_entry_of_several_cameras_needs_their_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"], S2: [""]})

    assert _expansion(ds, _recipe(TREX)).problems == ()


def test_many_entries_with_a_camera_without_a_name_are_counted(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {("g", f"s{n}"): ["", "a"] for n in range(8)})

    (problem,) = _expansion(ds, _recipe(TREX)).problems

    assert "g:s3, g:s4 and 3 more. " in problem.message


@pytest.mark.usefixtures("requires_ffmpeg")
def test_the_index_write_that_the_problem_names_gives_the_camera_a_name(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    media = ds.get_root("media_raw")
    for name, shade in (("left", 40), ("right", 200)):
        write_h264_mp4(media / f"{name}.mp4", shade=shade)
    left = MediaIndexScope(
        files=(media / "left.mp4",), group="g", sequence="s1", camera="a"
    )
    right = MediaIndexScope(files=(media / "right.mp4",), group="g", sequence="s1")
    _ = ds.write_media_index([left, right])
    assert _expansion(ds, _recipe(TREX)).problems

    _ = ds.write_media_index([replace(right, camera="b")])

    named = _expansion(ds, _recipe(TREX))
    assert named.problems == ()
    assert named.recipe.ids == ("trex@a", "trex@b")


# --- The entries to track again --------------------------------------------------


@pytest.fixture
def tracked_before(tmp_path: Path) -> Dataset:
    """``s2`` with readable tracks, and ``s1`` with tracks of unknown camera alone."""
    ds = _dataset(tmp_path, {S1: ["a", "b"], S2: ["c"]})
    _ = write_pre_camera_variant(ds, "trex", [PreCameraEntry("s1", "g")])
    _ = add_recorded_variant(ds, "trex", S2, camera="c")
    return ds


def test_an_entry_of_unknown_camera_joins_the_steps_that_track_it(
    tracked_before: Dataset,
) -> None:
    ds = tracked_before
    unpinned: _Document = {key: SPEED[key] for key in ("type", "feature")}
    recipe = _recipe(TREX, SPEED, {**unpinned, "id": "unpinned"})
    target = _target(ds, recipe)
    again = entries_to_track_again(unknown_camera_in_scope(ds, None, None))

    expansion = _expansion(ds, recipe, target | again)
    targets = _targets(ds, expansion, target, again)

    assert (target, again) == ({S2}, {S1})
    assert targets == {
        "trex": {S2},
        "trex@a": {S1},
        "trex@b": {S1},
        "speed-angvel": {S2},
        "speed-angvel@a": {S1},
        "speed-angvel@b": {S1},
        "unpinned": {S2},
    }


def test_a_request_scope_leaves_an_entry_of_unknown_camera_out(
    tracked_before: Dataset,
) -> None:
    unknown = unknown_camera_in_scope(tracked_before, None, Scope(entries=[S2]))

    assert entries_to_track_again(unknown) == frozenset()


def test_a_quarantined_entry_is_tracked_again_in_the_intended_entries_alone(
    tracked_before: Dataset,
) -> None:
    ds = tracked_before
    unknown = unknown_camera_in_scope(ds, None, None)
    left = entries_to_track_again(unknown, quarantined=[S1])
    intended = entries_to_track_again(unknown)
    recorded = _recorded(
        _recipe(TREX),
        ["trex", "trex@a", "trex@b"],
        {"trex": [S2], "trex@a": [S1], "trex@b": [S1]},
    )

    assert (left, intended) == (frozenset(), {S1})
    assert _targets(ds, recorded, [S2], left)["trex@a"] == frozenset()
    assert _targets(ds, recorded, [S2], intended)["trex@a"] == {S1}


# --- The expansion a request recorded --------------------------------------------


def test_a_request_reads_back_the_expansion_it_recorded(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"]})
    recipe = _recipe(TREX, SPEED)

    recorded = _recorded(recipe, CHAIN_IDS, {"trex@a": [S1], "trex@b": []})

    planned = _expansion(ds, recipe)
    assert recorded.recipe == planned.recipe
    assert recorded.cameras == planned.cameras
    assert recorded.bare_kept == planned.bare_kept == frozenset()
    # The index lists camera b of s1. The request recorded no entry for it.
    assert _targets(ds, recorded, [S1]) == {
        "trex@a": {S1},
        "trex@b": frozenset(),
        "speed-angvel@a": {S1},
        "speed-angvel@b": frozenset(),
    }


def test_a_reader_has_the_entries_that_any_step_it_reads_covers() -> None:
    recorded = _recorded(
        _two_parents(),
        [f"{name}@a" for name in _two_parents().ids],
        {"trex@a": [S1], "sleap@a": [S1, S2]},
    )

    targets = expansion_targets(
        recorded, frozenset({S1, S2}), {}, track_again=frozenset()
    )

    assert targets["speed-angvel@a"] == {S1}
    assert targets["merged@a"] == targets["below@a"] == {S1, S2}


def test_an_unreadable_record_names_its_request_when_it_is_known() -> None:
    plain = RecordedExpansionUnreadable("a step is missing")
    named = RecordedExpansionUnreadable("a step is missing", request_id="01HZ")

    assert plain.error_detail() is None
    assert named.error_detail() == {"request_id": "01HZ"}
    assert "request 01HZ records" in str(named)
    assert "the request records" in str(plain)
    assert plain.error_reason() == named.error_reason() == "request_unreadable"


def test_bare_ids_record_no_expansion_whatever_the_index_lists_now(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {S1: ["a", "b"]})
    recipe = _recipe(TREX, SPEED)

    recorded = _recorded(recipe, ["trex", "speed-angvel"], {})

    assert _expansion(ds, recipe).cameras
    assert recorded.recipe == recipe
    assert recorded.cameras == {}
    assert _targets(ds, recorded, [S1])["trex"] == {S1}


def test_an_entry_stays_under_the_id_that_covered_it(tmp_path: Path) -> None:
    """``s2`` has gained camera ``a``, and ``s3`` was indexed after the submission."""
    ds = _dataset(tmp_path, {S1: ["a", "b"], S2: ["a", "x"], S3: ["a", "b"]})
    recorded = _recorded(
        _recipe(TREX),
        ["trex", "trex@a", "trex@b"],
        {"trex": [S2], "trex@a": [S1], "trex@b": [S1]},
    )

    assert recorded.bare_kept == {"trex"}
    assert _targets(ds, recorded, [S1, S2, S3]) == {
        "trex": {S2},
        "trex@a": {S1},
        "trex@b": {S1},
    }
    assert _targets(ds, recorded, [S2])["trex@a"] == frozenset()


def test_a_camera_that_holds_the_separator_is_read_back_whole() -> None:
    recorded = _recorded(
        _recipe(TREX), ["trex@a@1", "trex@b"], {"trex@a@1": [S1], "trex@b": [S1]}
    )

    assert recorded.cameras == {"trex": ("a@1", "b")}


@pytest.mark.parametrize(
    ("step_ids", "camera_targets", "named"),
    [
        (CHAIN_IDS, {"trex@a": [S1]}, "'trex@b'"),
        (CHAIN_IDS, {}, "'trex@a' and 'trex@b'"),
        (CHAIN_IDS[:3], {"trex@a": [S1], "trex@b": [S1]}, "'speed-angvel@b'"),
        ((*CHAIN_IDS, "gone@a"), {"trex@a": [S1], "trex@b": [S1]}, "'gone@a'"),
    ],
)
def test_a_record_that_names_no_expansion_is_refused(
    step_ids: Sequence[str], camera_targets: Mapping[str, list[Entry]], named: str
) -> None:
    with pytest.raises(RecordedExpansionUnreadable) as raised:
        _ = recorded_expansion(
            _recipe(TREX, SPEED),
            step_ids,
            catalog=declaration_catalog(),
            camera_targets=camera_targets,
            request_id="01HZ",
        )

    assert named in str(raised.value)
    assert "request 01HZ records" in str(raised.value)
    assert raised.value.error_detail() == {"request_id": "01HZ"}
    assert raised.value.error_reason() == "request_unreadable"


def test_a_request_file_names_camera_targets_only_when_there_are_any(
    tmp_path: Path,
) -> None:
    plain = Request(request_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", recipe_digest="0" * 16)
    expanded = Request(
        request_id="01HZZZZZZZZZZZZZZZZZZZZZZY",
        recipe_digest="0" * 16,
        camera_targets={"trex": [], "trex@a": [S1]},
    )

    written = json.loads(save_request(tmp_path, plain).read_text())
    _ = save_request(tmp_path, expanded)

    assert "camera_targets" not in written
    assert load_request(tmp_path, plain.request_id) == plain
    assert load_request(tmp_path, expanded.request_id) == expanded
