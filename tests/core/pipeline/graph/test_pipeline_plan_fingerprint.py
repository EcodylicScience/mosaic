"""The fingerprint of a plan, and a submission refused when its plan has changed.

A caller reviews a plan and submits it later. The fingerprint names what the plan
found on the dataset. A submission given it is refused when a feature run or a
tracks entry has appeared in between.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.error_envelope import ErrorEnvelope, error_envelope
from mosaic.core.pipeline.feature_run_removal import remove_feature_run
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import serialize as serialize_module
from mosaic.core.pipeline.graph.digest import document_digest
from mosaic.core.pipeline.graph import (
    CleanupPolicy,
    Plan,
    PlanChanged,
    Recipe,
    asked_of,
    plan_fingerprint,
    plan_matches_fingerprint,
    plan_pipeline,
    plan_wire,
    plan_with_cleanup,
    pipelines_root,
    read_recipe,
    requests_matching,
    run_pipeline,
    submit_request,
)
from mosaic.core.scope import Scope
from mosaic.runlog import JsonlRunLog, new_execution_id, run_log_path
from tests.helpers import (
    without_column_cautions,
    LOOSE,
    SPEED_RECIPE,
    add_tracks_variant,
    calms21_dataset,
    convert_tracks_from_raw,
    drifted_templates,
    invoke_json,
    make_dataset,
    run_fresh,
    run_speed,
    speed_heading_recipe,
    speed_recipe,
    speed_recipe_stepping,
    templates_recipe,
)

VARIANT = "convert-trex.0.2-1111111111"

runner = CliRunner()


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Two schema-valid track tables before any feature run."""
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


def _fingerprint(dataset: Dataset) -> str:
    return plan_fingerprint(plan_pipeline(dataset, speed_recipe()))


def _recipe_argument(tmp_path: Path) -> str:
    path = tmp_path / "speed.recipe.json"
    _ = path.write_text(json.dumps(SPEED_RECIPE))
    return f"@{path}"


def test_one_plan_has_one_fingerprint_in_every_interpreter(tracked: Dataset) -> None:
    """The fingerprint sorts every set, whose iteration order differs per process."""
    code = (
        "import json\n"
        "from mosaic.core.dataset import open_dataset\n"
        "from mosaic.core.pipeline.graph import Recipe, plan_fingerprint, plan_pipeline\n"
        f"recipe = Recipe.model_validate(json.loads({json.dumps(SPEED_RECIPE)!r}))\n"
        f"dataset = open_dataset({str(tracked.manifest_path)!r})\n"
        "print(plan_fingerprint(plan_pipeline(dataset, recipe)))\n"
    )

    assert run_fresh(code) == _fingerprint(tracked)


def test_a_new_tracks_entry_changes_the_fingerprint(tracked: Dataset) -> None:
    before = _fingerprint(tracked)

    add_tracks_variant(tracked, VARIANT, "seq_c", std_format="mosaic_v1")

    assert _fingerprint(tracked) != before


def test_a_run_over_part_of_the_entries_changes_the_fingerprint(
    tracked: Dataset,
) -> None:
    """The plan's own work shrinks to the entries still missing, so it reads stale."""
    recipe = speed_heading_recipe("shared")
    reviewed = plan_pipeline(tracked, recipe)

    _ = run_pipeline(tracked, recipe, scope=Scope(entries=[("", "seq_a")]))
    current = plan_pipeline(tracked, recipe)

    assert asked_of(current.step("speed"), current) == (("", "seq_b"),)
    assert plan_fingerprint(current) != plan_fingerprint(reviewed)
    with pytest.raises(PlanChanged):
        _ = submit_request(tracked, recipe, expect_plan=plan_fingerprint(reviewed))


def test_another_recipe_finishing_a_shared_step_leaves_a_reviewed_fingerprint_valid(
    tracked: Dataset,
) -> None:
    """A step the plan shares with another recipe finishes without a conflict."""
    recipe = speed_heading_recipe("shared")
    reviewed = plan_pipeline(tracked, recipe)

    _ = run_pipeline(tracked, speed_recipe_stepping(1))
    current = plan_pipeline(tracked, recipe)

    assert reviewed.step("speed").status == "absent"
    assert current.step("speed").status == "complete"
    assert current.step("speed").run_id == reviewed.step("speed").run_id
    assert current.step("heading").status == "absent"
    assert plan_matches_fingerprint(current, plan_fingerprint(reviewed))
    submitted = submit_request(tracked, recipe, expect_plan=plan_fingerprint(reviewed))
    assert submitted.request_path.exists()


def test_the_fingerprint_carries_the_steps_the_plan_reuses(tracked: Dataset) -> None:
    recipe = speed_heading_recipe("shared")
    before = plan_fingerprint(plan_pipeline(tracked, recipe))

    _ = run_speed(tracked, 1)
    reused = plan_fingerprint(plan_pipeline(tracked, recipe))

    assert before.isalnum()
    assert reused.split(".")[0] == before
    assert reused != before


def test_a_reused_run_removed_after_review_is_a_conflict_and_writes_nothing(
    tracked: Dataset,
) -> None:
    """A reviewed plan that reuses a run is stale once the run is gone.

    A step that is absent and one that is complete are asked for the same entries
    under the same run id, so the digest alone cannot tell the plan that reuses a
    run from the plan that computes it again. The fingerprint names the reused
    steps, and the submission refuses when one of them is no longer complete.
    """
    recipe = speed_heading_recipe("shared")
    run_id = run_speed(tracked, 1)
    reviewed = plan_pipeline(tracked, recipe)
    storage = reviewed.step("speed").storage_name

    params = read_run_params(feature_run_root(tracked, storage, run_id)).params
    assert params is not None
    execution_id = new_execution_id()
    with JsonlRunLog(run_log_path(tracked.base_dir, execution_id), execution_id) as log:
        _ = remove_feature_run(
            tracked,
            storage,
            run_id,
            params=params,
            log=log,
            reason="removed by hand",
            superseded_by="",
        )
    current = plan_pipeline(tracked, recipe)

    assert reviewed.step("speed").status == "complete"
    assert current.step("speed").status == "absent"
    assert current.step("speed").run_id == run_id
    assert not plan_matches_fingerprint(current, plan_fingerprint(reviewed))
    with pytest.raises(PlanChanged) as raised:
        _ = submit_request(tracked, recipe, expect_plan=plan_fingerprint(reviewed))
    assert error_envelope(raised.value).kind == "conflict"
    assert not pipelines_root(tracked.base_dir).exists()


def test_a_fingerprint_that_names_no_reused_step_matches_a_plan_that_gained_some(
    tracked: Dataset,
) -> None:
    recipe = speed_heading_recipe("shared")
    reviewed = plan_fingerprint(plan_pipeline(tracked, recipe))

    _ = run_speed(tracked, 1)

    assert plan_matches_fingerprint(plan_pipeline(tracked, recipe), reviewed)


@pytest.mark.parametrize("tail", ["!", "bm90LWpzb24", "eyJhIjoxfQ"])
def test_a_fingerprint_with_a_malformed_reuse_list_matches_no_plan(
    tracked: Dataset, tail: str
) -> None:
    plan = plan_pipeline(tracked, speed_recipe())

    assert not plan_matches_fingerprint(plan, f"{plan_fingerprint(plan)}.{tail}")


def test_a_step_that_resolves_another_run_changes_the_fingerprint(
    tracked: Dataset,
) -> None:
    """A step below a conversion gains its run id when the conversion runs."""
    plan = plan_pipeline(tracked, speed_recipe())
    unresolved = replace(
        plan,
        steps=tuple(replace(step, run_id=None) for step in plan.steps),
    )

    assert plan.step("speed").run_id is not None
    assert plan_fingerprint(unresolved) != plan_fingerprint(plan)


def test_a_step_asked_for_other_entries_changes_the_fingerprint(
    tracked: Dataset,
) -> None:
    plan = plan_pipeline(tracked, speed_recipe())
    narrowed = replace(
        plan,
        steps=tuple(
            replace(
                step, spec=replace(step.spec, entries=Scope(entries=[("", "seq_a")]))
            )
            for step in plan.steps
        ),
    )

    assert asked_of(narrowed.step("speed"), narrowed) == (("", "seq_a"),)
    assert plan_fingerprint(narrowed) != plan_fingerprint(plan)


def test_drift_in_a_feature_steps_target_changes_the_fingerprint(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "converted")
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(dataset, speed_recipe())
    before = plan_pipeline(dataset, speed_recipe())

    convert_tracks_from_raw(dataset, VARIANT, "seq_a", n=9, std_format="mosaic_v1")
    after = plan_pipeline(dataset, speed_recipe())

    assert before.step("speed").spec.entries.is_unset
    assert after.step("speed").spec.entries.entry_pairs == {("", "seq_a")}
    assert len(after.step("speed").drift) == 1
    assert plan_fingerprint(after) != plan_fingerprint(before)


def test_the_same_tables_in_another_dataset_have_another_fingerprint(
    tracked: Dataset, tmp_path: Path
) -> None:
    """The manifest's uuid enters the fingerprint. A plan names its dataset."""
    other = make_dataset(tmp_path / "other")
    add_tracks_variant(other, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")

    assert _fingerprint(other) != _fingerprint(tracked)


def test_the_plan_wire_reports_the_fingerprint(tracked: Dataset) -> None:
    plan = plan_pipeline(tracked, speed_recipe())

    assert plan_wire(plan).fingerprint == plan_fingerprint(plan)


def test_the_fingerprint_ignores_the_sample_size(tracked: Dataset) -> None:
    plan = plan_pipeline(tracked, speed_recipe())

    assert plan_wire(plan, missing_sample=0).fingerprint == plan_fingerprint(plan)
    assert plan_wire(plan, missing_sample=1).fingerprint == plan_fingerprint(plan)


def test_the_fingerprint_ignores_open_requests(tracked: Dataset) -> None:
    before = _fingerprint(tracked)
    _ = submit_request(tracked, speed_recipe())
    plan = plan_pipeline(tracked, speed_recipe())
    unended = requests_matching(tracked.base_dir, plan.recipe_digest, Scope())

    wire = plan_wire(plan, open_requests=unended)

    assert len(wire.open_requests) == 1
    assert wire.fingerprint == plan_fingerprint(plan) == before


def test_cautions_and_whole_dataset_leave_the_fingerprint_unchanged(
    tracked: Dataset,
) -> None:
    """A plan over the whole dataset and one naming its every entry share one."""
    whole = plan_pipeline(tracked, speed_recipe(), scope=Scope())
    named = plan_pipeline(
        tracked, speed_recipe(), scope=Scope(entries=[("", "seq_a"), ("", "seq_b")])
    )

    whole_cautions = without_column_cautions(plan_wire(whole).cautions)
    named_cautions = without_column_cautions(plan_wire(named).cautions)
    assert whole_cautions != named_cautions == []
    assert plan_fingerprint(whole) == plan_fingerprint(named)


def test_a_current_fingerprint_submits(tracked: Dataset) -> None:
    fingerprint = _fingerprint(tracked)

    submitted = submit_request(tracked, speed_recipe(), expect_plan=fingerprint)

    assert submitted.request_path.exists()
    assert plan_fingerprint(submitted.plan) == fingerprint


def test_a_stale_fingerprint_is_a_conflict_and_writes_nothing(
    tracked: Dataset,
) -> None:
    stale = _fingerprint(tracked)
    add_tracks_variant(tracked, VARIANT, "seq_c", std_format="mosaic_v1")

    with pytest.raises(PlanChanged) as raised:
        _ = submit_request(tracked, speed_recipe(), expect_plan=stale)

    envelope = error_envelope(raised.value)
    assert envelope.kind == "conflict"
    assert envelope.detail == {"expected": stale, "found": _fingerprint(tracked)}
    assert not pipelines_root(tracked.base_dir).exists()


# --- the CLI ---------------------------------------------------------------------


def test_plan_json_reports_the_fingerprint(tracked: Dataset, tmp_path: Path) -> None:
    payload = invoke_json(
        [
            "pipeline",
            "plan",
            "--recipe",
            _recipe_argument(tmp_path),
            "--manifest",
            str(tracked.manifest_path),
            "--json",
        ]
    )

    assert payload["fingerprint"] == _fingerprint(tracked)


def test_submit_with_a_stale_expected_plan_exits_with_a_conflict(
    tracked: Dataset, tmp_path: Path
) -> None:
    stale = _fingerprint(tracked)
    add_tracks_variant(tracked, VARIANT, "seq_c", std_format="mosaic_v1")

    result = runner.invoke(
        app,
        [
            "pipeline",
            "submit",
            "--recipe",
            _recipe_argument(tmp_path),
            "--manifest",
            str(tracked.manifest_path),
            "--expect-plan",
            stale,
            "--json",
        ],
    )

    assert result.exit_code == 1
    assert ErrorEnvelope.model_validate_json(result.stdout).kind == "conflict"
    assert not pipelines_root(tracked.base_dir).exists()


def test_submit_with_the_current_expected_plan_reports_it(
    tracked: Dataset, tmp_path: Path
) -> None:
    fingerprint = _fingerprint(tracked)

    payload = invoke_json(
        [
            "pipeline",
            "submit",
            "--recipe",
            _recipe_argument(tmp_path),
            "--manifest",
            str(tracked.manifest_path),
            "--expect-plan",
            fingerprint,
            "--json",
        ]
    )

    assert payload["plan_fingerprint"] == fingerprint


def test_an_integral_float_and_its_integer_plan_one_fingerprint(
    tracked: Dataset,
) -> None:
    def fingerprint(step_size: object) -> str:
        document = json.loads(json.dumps(SPEED_RECIPE))
        document["steps"][0]["params"] = {"step_size": step_size}
        return plan_fingerprint(plan_pipeline(tracked, Recipe.model_validate(document)))

    assert fingerprint(1.0) == fingerprint(1)


def test_a_plan_without_cleanup_fingerprints_as_before(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = run_speed(tracked, 1)
    digested: list[Mapping[str, object]] = []
    digest = serialize_module.document_digest

    def capture(document: dict[str, JsonValue]) -> str:
        digested.append(document)
        return digest(document)

    monkeypatch.setattr(serialize_module, "document_digest", capture)
    plain = plan_pipeline(tracked, speed_recipe_stepping(2))
    unasked = plan_with_cleanup(tracked, speed_recipe_stepping(2), cleanup=None)

    assert plan_fingerprint(unasked) == plan_fingerprint(plain)
    assert set(digested[-1]) == {"dataset", "recipe", "steps"}
    assert plan_wire(unasked).cleanup is None


def test_a_new_superseded_run_changes_a_cleanup_fingerprint(tracked: Dataset) -> None:
    _ = run_speed(tracked, 1)
    recipe = speed_recipe_stepping(2)
    before = plan_fingerprint(plan_with_cleanup(tracked, recipe, cleanup=LOOSE))
    plain = plan_fingerprint(plan_pipeline(tracked, recipe))

    _ = run_speed(tracked, 3)

    after = plan_fingerprint(plan_with_cleanup(tracked, recipe, cleanup=LOOSE))
    assert after != before
    assert plan_fingerprint(plan_pipeline(tracked, recipe)) == plain
    assert before != plain


def test_the_cleanup_policy_enters_the_fingerprint(tracked: Dataset) -> None:
    _ = run_speed(tracked, 1)
    recipe = speed_recipe_stepping(2)

    loose = plan_with_cleanup(tracked, recipe, cleanup=LOOSE)
    strict = plan_with_cleanup(
        tracked, recipe, cleanup=CleanupPolicy(keep_newest=5, min_age_hours=0)
    )

    assert plan_fingerprint(loose) != plan_fingerprint(strict)
    assert plan_wire(loose).fingerprint == plan_fingerprint(loose)


def test_a_cleanup_fingerprint_holds_no_time_or_size(tracked: Dataset) -> None:
    """Ages and sizes move between plan and submit; only the set removed counts."""
    old = run_speed(tracked, 1)
    recipe = speed_recipe_stepping(2)
    now = datetime.datetime.now(datetime.UTC)
    first = plan_with_cleanup(tracked, recipe, cleanup=LOOSE, now=now)
    run_root = tracked.get_root("features") / "speed-angvel__from__tracks" / old
    _ = (run_root / "grown.bin").write_bytes(b"x" * 4096)

    later = plan_with_cleanup(
        tracked, recipe, cleanup=LOOSE, now=now + datetime.timedelta(days=3)
    )

    assert first.cleanup is not None
    assert later.cleanup is not None
    assert later.cleanup.removable_bytes > first.cleanup.removable_bytes
    assert plan_fingerprint(later) == plan_fingerprint(first)


def test_a_retirement_enters_the_fingerprint_only_when_given(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = run_pipeline(tracked, speed_heading_recipe())
    recipe = speed_recipe_stepping(2)
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)
    digested: list[dict[str, JsonValue]] = []
    digest = serialize_module.document_digest

    def capture(document: dict[str, JsonValue]) -> str:
        digested.append(document)
        return digest(document)

    monkeypatch.setattr(serialize_module, "document_digest", capture)
    plain = plan_with_cleanup(tracked, recipe, cleanup=LOOSE, now=later)
    retiring = plan_with_cleanup(
        tracked, recipe, cleanup=LOOSE, now=later, retire=[ran.recipe_digest]
    )
    _ = plan_fingerprint(plain)
    _ = plan_fingerprint(retiring)

    plain_cleanup, retiring_cleanup = digested[-2]["cleanup"], digested[-1]["cleanup"]
    assert isinstance(plain_cleanup, dict)
    assert isinstance(retiring_cleanup, dict)
    assert set(plain_cleanup) == {"policy", "remove"}
    assert retiring_cleanup["retire"] == [ran.recipe_digest]
    assert plan_fingerprint(plain) != plan_fingerprint(retiring)
    assert plan_wire(retiring).fingerprint == plan_fingerprint(retiring)


@pytest.mark.parametrize("reviewed_with", [True, False])
def test_a_retirement_must_be_the_one_the_plan_was_reviewed_with(
    tracked: Dataset, lapsed_request_holds: None, reviewed_with: bool
) -> None:
    ran = run_pipeline(tracked, speed_heading_recipe())
    recipe = speed_recipe_stepping(2)
    retire = [ran.recipe_digest]
    reviewed = plan_fingerprint(
        plan_with_cleanup(
            tracked, recipe, cleanup=LOOSE, retire=retire if reviewed_with else []
        )
    )

    with pytest.raises(PlanChanged):
        _ = submit_request(
            tracked,
            recipe,
            cleanup=LOOSE,
            expect_plan=reviewed,
            retire=[] if reviewed_with else retire,
        )
    submitted = submit_request(
        tracked,
        recipe,
        cleanup=LOOSE,
        expect_plan=reviewed,
        retire=retire if reviewed_with else [],
    )

    assert submitted.request.cleanup is not None
    assert submitted.request.cleanup.retired == (retire if reviewed_with else [])


def test_a_plan_without_a_variant_keeps_its_fingerprint(tracked: Dataset) -> None:
    """No variant adds no key, so a plan's fingerprint is what it was."""
    from mosaic.core.pipeline.graph.digest import document_digest
    from mosaic.core.pipeline.graph.serialize import (
        _step_fingerprint,  # pyright: ignore[reportPrivateUsage]
    )

    plan = plan_pipeline(tracked, speed_recipe())
    legacy = document_digest(
        {
            "dataset": plan.dataset_uuid,
            "recipe": plan.recipe_digest,
            "steps": [
                _step_fingerprint(planned, plan)
                for planned in sorted(plan.steps, key=lambda step: step.step_id)
            ],
        }
    )

    assert plan.tracks_run_id is None
    assert plan_fingerprint(plan) == legacy


def test_a_request_variant_enters_the_fingerprint(tracked: Dataset) -> None:
    """The same runs read through a named variant are a plan of their own."""
    unnamed = plan_pipeline(tracked, speed_recipe())
    named = plan_pipeline(tracked, speed_recipe(), tracks_run_id=VARIANT)

    assert named.tracks_run_id == VARIANT
    assert named.run_ids == unnamed.run_ids
    assert plan_fingerprint(named) != plan_fingerprint(unnamed)


def test_a_refit_enters_the_fingerprint(tmp_path: Path) -> None:
    """A plan reviewed before its fit drifted reads stale once a refit is due."""
    dataset = drifted_templates(tmp_path / "fitted", variant=VARIANT)
    plan = plan_pipeline(dataset, templates_recipe())
    unnamed = replace(
        plan, steps=tuple(replace(step, refit=None) for step in plan.steps)
    )

    assert plan.step("templates").refit is not None
    assert plan_fingerprint(plan) != plan_fingerprint(unnamed)


def test_a_plan_without_a_refit_keeps_its_fingerprint(tracked: Dataset) -> None:
    """Each step of a plan without a refit fingerprints the fields it did."""
    _ = run_pipeline(tracked, templates_recipe())
    plan = plan_pipeline(tracked, templates_recipe())
    steps: list[JsonValue] = [
        {
            "step": planned.step_id,
            "run_id": planned.run_id,
            "target": len(planned.coverage.target),
            "drift": len(planned.drift),
            "asked": [list(entry) for entry in asked_of(planned, plan)],
        }
        for planned in sorted(plan.steps, key=lambda step: step.step_id)
    ]

    assert [planned.refit for planned in plan.steps] == [None, None]
    digest, _, reused = plan_fingerprint(plan).partition(".")
    assert digest == document_digest(
        {"dataset": plan.dataset_uuid, "recipe": plan.recipe_digest, "steps": steps}
    )
    assert reused


def test_a_written_storage_changes_the_fingerprint_of_one_variant(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})

    def planned(params: dict[str, JsonValue]) -> Plan:
        step: dict[str, JsonValue] = {
            "id": "convert",
            "type": "op",
            "kind": "convert-tracks",
            "params": {"source_format": "calms21_npy", **params},
        }
        return plan_pipeline(ds, read_recipe({"steps": [step]}))

    unset, stored = planned({}), planned({"store": "table"})

    assert plan_fingerprint(stored) != plan_fingerprint(unset)
    assert stored.step("convert").run_id == unset.step("convert").run_id
