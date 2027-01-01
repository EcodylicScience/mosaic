"""Maintaining a dataset that holds feature definitions: cleanup, reconcile, verify.

Each is a read of the definitions: it holds a ``load=False`` scope, rebuilds a
run's feature from the sidecar of the digest the run recorded, and imports no
source. Verify alone loads a source, the version a step's plan pins, to refit
that step.

A definition whose params name a run is maintained with that run: ``cleanup``
keeps it, ``reconcile`` moves the two together, and ``verify`` hands the
definition its tables.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Final, NamedTuple

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import reconcile as reconcile_module
from mosaic.core.pipeline.definitions import sidecar as sidecar_module
from mosaic.core.pipeline.definitions.scope import (
    DefinitionScope,
    clear_definition_caches,
    current_scope,
    definition_scope,
)
from mosaic.core.pipeline.definitions.store import (
    DEFINITIONS_ROOT,
    DefinitionCorrupt,
    DefinitionReferenceMissing,
    FeatureDefinitionsNotAllowed,
    definition_module_name,
    list_versions,
)
from mosaic.core.pipeline.definitions.define import (
    define_feature,
    load_feature_definition,
)
from mosaic.core.pipeline.graph import (
    CleanupPlan,
    CleanupPolicy,
    Plan,
    Recipe,
    Request,
    RetirementKeeper,
    plan_fingerprint,
    plan_pipeline,
    plan_retirement,
    plan_with_cleanup,
    run_cleanup,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph import cleanup as cleanup_module
from mosaic.core.pipeline.graph import plan as plan_module
from mosaic.core.pipeline.graph import resolve as resolve_module
from mosaic.core.pipeline.graph.resolve import build_feature, run_reference_fields
from mosaic.core.pipeline.graph.step import execute_step
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
    fit_drift,
)
from mosaic.core.pipeline.inventory.params import read_linked_run_params
from mosaic.core.pipeline.job import CancelToken
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from mosaic.core.pipeline.verify import verify_plan
from mosaic.core.scope import Scope
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_STORAGE,
    APPLYING_SOURCE,
    BOUT_TOTAL_NAME,
    BOUT_TOTAL_SOURCE,
    BOUTS_NAME,
    BOUTS_SOURCE,
    BOUTS_STORAGE,
    GLOBAL_NAME,
    GLOBAL_SOURCE,
    HELPED_MEAN_NAME,
    HELPED_MEAN_SOURCE,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    IN_BOUT_STORAGE,
    LOOSE,
    MEAN_HELPER_NAME,
    MEAN_HELPER_SOURCE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    TABLED_NAME,
    TABLED_SOURCE,
    TABLED_STORAGE,
    TABLED_TABLE,
    add_track_sequences,
    add_tracks_variant,
    applying_instance,
    assert_no_run_names_a_gone_directory,
    defined_dataset,
    empty_tracks_table,
    files_digest,
    fits_noted,
    fit_over,
    forget_imported_definitions,
    imported_definitions,
    make_dataset,
    named_recipe,
    noting_definition_loads,
    noting_loaded_entries,
    reasons_by_run,
    record_open_attempt,
    run_id_of,
    run_speed,
    shift_feature_run,
    speed_recipe_stepping,
    tree_snapshot,
    verify_saves_without,
)

SLUG: Final = f"def:{MINIMAL_NAME}"
STORAGE: Final = f"def.{MINIMAL_NAME}__from__tracks"
SECOND_SOURCE: Final = MINIMAL_SOURCE.replace(
    "scale: float = 1.0", "scale: float = 2.0"
).replace('version = "1"', 'version = "2"')
"""A second version of ``MINIMAL_SOURCE``, of another default and version."""

MODEL_FREE_SOURCE: Final = GLOBAL_SOURCE.replace(
    f'name = "{GLOBAL_NAME}"', f'name = "{APPLYING_NAME}"'
).replace('version = "1"', 'version = "2"')
"""A next version of ``APPLYING_SOURCE`` that holds no ``model`` param."""

LATER: Final = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=30)
"""An instant after every request's hold window."""


def _recipe(feature: str) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "maintained",
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": feature,
                    "inputs": ["tracks"],
                }
            ],
        }
    )


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _run_of(name: str, source: str, dataset: Dataset) -> str:
    """Run ``def:<name>`` pinned to the version that *source* defined."""
    recipe = _recipe(f"def:{name}@{_digest(source)}")
    (outcome,) = run_pipeline(dataset, recipe).outcomes
    assert outcome.run_id is not None
    return outcome.run_id


def _cleanup(
    dataset: Dataset, recipe: Recipe, policy: CleanupPolicy = LOOSE
) -> CleanupPlan:
    plan = plan_with_cleanup(dataset, recipe, cleanup=policy, now=LATER)
    assert plan.cleanup is not None
    return plan.cleanup


def _then[**P, R](fn: Callable[P, R], act: Callable[[], object]) -> Callable[P, R]:
    """*fn*, which runs *act* after each call and returns what the call returned."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        found = fn(*args, **kwargs)
        _ = act()
        return found

    return wrapper


def _noting_scopes(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str
) -> list[DefinitionScope | None]:
    """Replace ``module.<name>`` with itself, noting the scope each call finds."""
    seen: list[DefinitionScope | None] = []
    original: Callable[..., object] = vars(module)[name]

    @functools.wraps(original)
    def noting(*args: object, **kwargs: object) -> object:
        seen.append(current_scope())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, noting)
    return seen


def _finding_of(dataset: Dataset, run_id: str) -> tuple[str, str]:
    """The verdict and the reason a dry-run reconcile reports for *run_id*."""
    report = dataset.reconcile(only=("features",))
    (finding,) = (each for each in report.findings if each.old_address == run_id)
    return finding.verdict, finding.reason


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})


# --- cleanup ----------------------------------------------------------------------


@pytest.fixture
def speed_dataset(tmp_path: Path) -> Dataset:
    """A dataset holding a superseded ``speed-angvel`` run beside two definitions."""
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))
    _ = define_feature(ds, MINIMAL_NAME, MINIMAL_SOURCE)
    _ = define_feature(ds, APPLYING_NAME, APPLYING_SOURCE)
    return ds


def test_a_definition_storage_whose_params_hold_a_model_reads_every_run(
    speed_dataset: Dataset,
) -> None:
    """A run of unknown params reads every run when its sidecar declares a ``model``."""
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=APPLYING_STORAGE)

    cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}
    assert not imported_definitions()


def test_a_definition_storage_whose_params_hold_no_model_reads_no_run(
    speed_dataset: Dataset,
) -> None:
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=STORAGE)

    cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "superseded"}


def test_a_run_of_unknown_version_reads_every_run_when_any_version_declares_a_model(
    speed_dataset: Dataset,
) -> None:
    """The version that wrote a run with no ``params.json`` is unknown."""
    _ = define_feature(speed_dataset, APPLYING_NAME, MODEL_FREE_SOURCE)
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=APPLYING_STORAGE)

    cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


# --- a run of a version that is not current -------------------------------------------


def test_a_run_of_a_version_other_than_current_is_superseded_by_the_rules_of_every_run(
    dataset: Dataset,
) -> None:
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    second = _run_of(MINIMAL_NAME, SECOND_SOURCE, dataset)
    assert first != second

    current = _cleanup(dataset, _recipe(SLUG))
    newest = _cleanup(
        dataset, _recipe(SLUG), CleanupPolicy(keep_newest=1, min_age_hours=0)
    )
    first_digest = _digest(MINIMAL_SOURCE)
    pinned = _cleanup(dataset, _recipe(f"{SLUG}@{first_digest}"))

    assert [(run.run_id, run.reason) for run in current.runs] == [(first, "superseded")]
    assert [(run.run_id, run.reason) for run in newest.runs] == [(first, "newest")]
    assert [(run.run_id, run.reason) for run in pinned.runs] == [(second, "superseded")]


def test_a_running_request_of_a_pinned_version_holds_every_run_of_the_definition(
    dataset: Dataset,
) -> None:
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    second = _run_of(MINIMAL_NAME, SECOND_SOURCE, dataset)
    pinned = _recipe(f"{SLUG}@{_digest(SECOND_SOURCE)}")
    named = Recipe.model_validate({**pinned.model_dump(mode="json"), "name": "other"})
    _ = submit_request(dataset, named)

    cleanup = _cleanup(dataset, _recipe(SLUG))

    assert {run.run_id: run.reason for run in cleanup.runs} == {
        first: "held_by_request"
    }
    assert second not in reasons_by_run(cleanup)


def test_a_request_of_a_pinned_version_submitted_during_a_cleanup_holds_its_runs(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    first_class = load_feature_definition(dataset, f"{SLUG}@{_digest(MINIMAL_SOURCE)}")
    first = run_feature(dataset, first_class()).run_id
    recipe = _recipe(SLUG)
    plan = plan_with_cleanup(dataset, recipe, cleanup=LOOSE, now=LATER)
    request = submit_request(
        dataset, recipe, cleanup=LOOSE, expect_plan=plan_fingerprint(plan)
    ).request
    assert request.cleanup is not None
    assert [target.run_id for target in request.cleanup.approved] == [first]
    _ = execute_step(dataset, request, "d")
    pinned = _recipe(f"{SLUG}@{_digest(MINIMAL_SOURCE)[:12]}")
    named = Recipe.model_validate({**pinned.model_dump(mode="json"), "name": "other"})
    monkeypatch.setattr(
        cleanup_module,
        "plan_cleanup",
        _then(cleanup_module.plan_cleanup, lambda: submit_request(dataset, named)),
    )

    outcome = run_cleanup(dataset, request, token=CancelToken(), now=LATER)

    assert [(run_id, reason) for _, run_id, reason in outcome.kept] == [
        (first, "held_by_request")
    ]
    assert feature_run_root(dataset, STORAGE, str(first)).is_dir()


def test_cleanup_of_unknown_params_reads_the_sidecars_under_a_load_scope(
    speed_dataset: Dataset,
) -> None:
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=APPLYING_STORAGE)
    forget_imported_definitions()

    with definition_scope(speed_dataset, load=True):
        cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}
    assert not imported_definitions()


def test_a_definition_whose_sidecar_cannot_be_read_may_declare_a_run_reference(
    speed_dataset: Dataset,
) -> None:
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=STORAGE)
    directory = speed_dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME
    for version in list_versions(directory):
        _ = (directory / f"{version.stem}.json").write_text("{")

    cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


def test_a_definition_whose_directory_was_removed_may_declare_a_run_reference(
    speed_dataset: Dataset,
) -> None:
    old = run_speed(speed_dataset, 1)
    _ = record_open_attempt(speed_dataset, "", target=STORAGE)
    shutil.rmtree(speed_dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME)

    cleanup = _cleanup(speed_dataset, speed_recipe_stepping(2))

    assert reasons_by_run(cleanup) == {old: "read_by"}


# --- reconcile and verify ----------------------------------------------------------


def test_reconcile_reads_the_first_versions_run_after_an_edit(
    dataset: Dataset,
) -> None:
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    forget_imported_definitions()
    before = tree_snapshot(dataset.base_dir)

    verdict, reason = _finding_of(dataset, first)

    assert (verdict, reason) == ("ok", "identifier and scheme current")
    assert not imported_definitions()
    assert tree_snapshot(dataset.base_dir) == before


def test_reconcile_reads_a_run_under_a_scope_pinned_to_another_version(
    dataset: Dataset,
) -> None:
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    pins = {MINIMAL_NAME: _digest(SECOND_SOURCE)}

    with definition_scope(dataset, load=False, pins=pins):
        verdict, reason = _finding_of(dataset, first)

    assert (verdict, reason) == ("ok", "identifier and scheme current")


def test_reconcile_reports_a_run_whose_version_was_removed_by_hand(
    dataset: Dataset,
) -> None:
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    first_digest = _digest(MINIMAL_SOURCE)
    directory = dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME
    for version in list_versions(directory):
        if version.digest == first_digest:
            for path in directory.glob(f"{version.stem}.*"):
                path.unlink()
    forget_imported_definitions()

    verdict, reason = _finding_of(dataset, first)

    assert verdict == "unresolvable_pre_provenance"
    assert first_digest[:12] in reason
    assert not imported_definitions()


def test_reconcile_reports_a_definition_run_that_records_no_definition(
    dataset: Dataset,
) -> None:
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    params = feature_run_root(dataset, STORAGE, first) / "params.json"
    _ = params.write_text(params.read_text().replace('"_definition"', '"_unrecorded"'))

    verdict, reason = _finding_of(dataset, first)

    assert verdict == "unresolvable_pre_provenance"
    assert "records no definition" in reason


def test_verify_refits_the_first_versions_run_after_an_edit(
    tmp_path: Path,
) -> None:
    """The step is refitted from the version its plan pins, and from no other."""
    ds = defined_dataset(tmp_path, {GLOBAL_NAME: GLOBAL_SOURCE})
    first = _run_of(GLOBAL_NAME, GLOBAL_SOURCE, ds)
    _ = define_feature(ds, GLOBAL_NAME, GLOBAL_SOURCE.replace('"1"', '"2"'))
    digest = _digest(GLOBAL_SOURCE)
    plan = plan_pipeline(ds, _recipe(f"def:{GLOBAL_NAME}@{digest}"))
    assert plan.step("d").run_id == first
    forget_imported_definitions()
    before = tree_snapshot(ds.base_dir)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert (verdict.status, verdict.role) == ("ok", "fit"), verdict.reason
    assert report.ok
    assert imported_definitions() == [definition_module_name(GLOBAL_NAME, digest)]
    assert tree_snapshot(ds.base_dir) == before
    assert current_scope() is None


def _tabled_fit(tmp_path: Path) -> tuple[Dataset, Plan]:
    """A dataset holding the run of ``TABLED_SOURCE``'s fit, and its plan."""
    ds = defined_dataset(tmp_path, {TABLED_NAME: TABLED_SOURCE})
    _ = _run_of(TABLED_NAME, TABLED_SOURCE, ds)
    return ds, plan_pipeline(ds, _recipe(f"def:{TABLED_NAME}@{_digest(TABLED_SOURCE)}"))


def _tabled_path(ds: Dataset, plan: Plan) -> Path:
    return (
        feature_run_root(ds, TABLED_STORAGE, str(plan.step("d").run_id)) / TABLED_TABLE
    )


def test_verify_compares_the_table_a_fitting_definition_declares(
    tmp_path: Path,
) -> None:
    ds, plan = _tabled_fit(tmp_path)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert (verdict.status, verdict.role) == ("ok", "fit"), verdict.reason
    assert [(s.file, s.status) for s in verdict.state] == [
        ("mean.pkl", "unchecked"),
        (TABLED_TABLE, "ok"),
    ]


def test_verify_refuses_a_stored_fit_that_lacks_a_declared_table(
    tmp_path: Path,
) -> None:
    ds, plan = _tabled_fit(tmp_path)
    _tabled_path(ds, plan).unlink()

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert verdict.status == "error"
    assert verdict.reason == f"{TABLED_TABLE} is missing from the stored run"


def test_verify_refuses_a_scratch_fit_that_lacks_a_declared_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, plan = _tabled_fit(tmp_path)
    forget_imported_definitions()
    verify_saves_without(monkeypatch, TABLED_TABLE)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert verdict.status == "error"
    assert verdict.reason == f"{TABLED_TABLE} is missing from the new fit"


def test_verify_reports_a_declared_table_with_one_cell_changed(
    tmp_path: Path,
) -> None:
    ds, plan = _tabled_fit(tmp_path)
    path = _tabled_path(ds, plan)
    stored = pd.read_parquet(path)
    stored["mean"] = stored["mean"] + 1.0
    stored.to_parquet(path)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert verdict.status == "differs"
    assert [(s.file, s.status, s.max_abs_diff) for s in verdict.state] == [
        ("mean.pkl", "unchecked", 0.0),
        (TABLED_TABLE, "differs", 1.0),
    ]


SPREAD_NAME: Final = "spread-distance"
SPREAD_SOURCE: Final = GLOBAL_SOURCE.replace(
    f'name = "{GLOBAL_NAME}"', f'name = "{SPREAD_NAME}"'
)
"""A second fitting definition, of another name."""


def test_verify_loads_each_definition_only_for_its_own_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = defined_dataset(
        tmp_path, {GLOBAL_NAME: GLOBAL_SOURCE, SPREAD_NAME: SPREAD_SOURCE}
    )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": step_id,
                    "type": "feature",
                    "feature": f"def:{name}",
                    "inputs": ["tracks"],
                }
                for step_id, name in (("a", GLOBAL_NAME), ("b", SPREAD_NAME))
            ],
        }
    )
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    forget_imported_definitions()
    events = noting_definition_loads(monkeypatch, resolve_module)

    report = verify_plan(ds, plan)

    assert [verdict.status for verdict in report.steps] == ["ok", "ok"]
    planned = [plan.step(step_id).spec.feature for step_id in ("a", "b")]
    assert [slug for kind, slug in events if kind == "load"] == planned
    for index, (kind, slug) in enumerate(events):
        if kind == "load":
            assert events[index - 1] == ("build", slug)


# --- versions with helper files ------------------------------------------------------

FIRST_HELPERS: Final = {MEAN_HELPER_NAME: MEAN_HELPER_SOURCE}
SECOND_HELPERS: Final = {MEAN_HELPER_NAME: MEAN_HELPER_SOURCE + "# A second one.\n"}
FIRST_HELPED_DIGEST: Final = files_digest(HELPED_MEAN_SOURCE, FIRST_HELPERS)
FIRST_HELPED: Final = f"def:{HELPED_MEAN_NAME}@{FIRST_HELPED_DIGEST}"


@pytest.fixture
def helped(tmp_path: Path) -> tuple[Dataset, str]:
    """A dataset with a run of a version with helpers that is no longer current.

    Returns:
        The dataset and the run's id.
    """
    ds = defined_dataset(
        tmp_path,
        {HELPED_MEAN_NAME: HELPED_MEAN_SOURCE},
        {HELPED_MEAN_NAME: FIRST_HELPERS},
    )
    # A bare run, which no request records and therefore none holds from cleanup.
    first = run_feature(ds, load_feature_definition(ds, FIRST_HELPED)()).run_id
    assert first is not None
    _ = define_feature(ds, HELPED_MEAN_NAME, HELPED_MEAN_SOURCE, SECOND_HELPERS)
    forget_imported_definitions()
    return ds, first


def test_reconcile_reads_the_run_of_an_older_version_with_helpers(
    helped: tuple[Dataset, str],
) -> None:
    ds, first = helped
    before = tree_snapshot(ds.base_dir)

    verdict, reason = _finding_of(ds, first)

    assert (verdict, reason) == ("ok", "identifier and scheme current")
    assert not imported_definitions()
    assert tree_snapshot(ds.base_dir) == before


def test_verify_refits_an_older_version_with_its_helpers(
    helped: tuple[Dataset, str],
) -> None:
    ds, first = helped
    plan = plan_pipeline(ds, _recipe(FIRST_HELPED))
    assert plan.step("d").run_id == first
    forget_imported_definitions()
    before = tree_snapshot(ds.base_dir)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert (verdict.status, verdict.role) == ("ok", "fit"), verdict.reason
    module_name = definition_module_name(HELPED_MEAN_NAME, FIRST_HELPED_DIGEST)
    assert sorted(imported_definitions()) == [
        module_name,
        f"{module_name}.{MEAN_HELPER_NAME}",
    ]
    assert tree_snapshot(ds.base_dir) == before


def test_cleanup_removes_an_older_run_and_no_file_of_a_definition(
    helped: tuple[Dataset, str],
) -> None:
    ds, first = helped
    definitions = ds.get_root(DEFINITIONS_ROOT)
    recipe = _recipe(f"def:{HELPED_MEAN_NAME}")
    plan = plan_with_cleanup(ds, recipe, cleanup=LOOSE, now=LATER)
    request = submit_request(
        ds, recipe, cleanup=LOOSE, expect_plan=plan_fingerprint(plan)
    ).request
    _ = execute_step(ds, request, "d")
    before = tree_snapshot(definitions)
    assert len(list(definitions.rglob(f"{MEAN_HELPER_NAME}.py"))) == 2

    outcome = run_cleanup(ds, request, token=CancelToken(), now=LATER)

    assert outcome.status == "finished"
    storage = f"def.{HELPED_MEAN_NAME}__from__tracks"
    assert not feature_run_root(ds, storage, first).exists()
    assert tree_snapshot(definitions) == before


# --- a disabled scope ---------------------------------------------------------------


@pytest.fixture(params=["no-dataset", "same-dataset", "another-dataset"])
def disabled(
    request: pytest.FixtureRequest, dataset: Dataset, tmp_path: Path
) -> Dataset | None:
    """The dataset a disabled scope is entered for."""
    return {
        "no-dataset": None,
        "same-dataset": dataset,
        "another-dataset": make_dataset(tmp_path / "another"),
    }[request.param]


def test_reconcile_inside_a_disabled_scope_keeps_it_disabled(
    dataset: Dataset, disabled: Dataset | None
) -> None:
    first = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    forget_imported_definitions()

    with definition_scope(disabled, load=False, allowed=False) as outer:
        verdict, reason = _finding_of(dataset, first)
        assert current_scope() is outer

    assert verdict == "unresolvable_pre_provenance"
    assert "not allowed" in reason
    assert outer.allowed is False
    assert not imported_definitions()


def test_verify_inside_a_disabled_scope_keeps_it_disabled(
    dataset: Dataset, disabled: Dataset | None
) -> None:
    _ = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, dataset)
    plan: Plan = plan_pipeline(dataset, _recipe(SLUG))
    forget_imported_definitions()

    with definition_scope(disabled, load=False, allowed=False) as outer:
        with pytest.raises(FeatureDefinitionsNotAllowed):
            _ = verify_plan(dataset, plan)
        assert current_scope() is outer

    assert not imported_definitions()


@pytest.fixture
def approved_cleanup(dataset: Dataset) -> Request:
    """A request whose steps ran and whose cleanup is approved."""
    recipe = _recipe(SLUG)
    plan = plan_with_cleanup(dataset, recipe, cleanup=LOOSE)
    request = submit_request(
        dataset, recipe, cleanup=LOOSE, expect_plan=plan_fingerprint(plan)
    ).request
    _ = execute_step(dataset, request, "d")
    return request


def test_cleanup_inside_a_disabled_scope_keeps_it_disabled(
    dataset: Dataset,
    approved_cleanup: Request,
    disabled: Dataset | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _noting_scopes(monkeypatch, plan_module, "plan_pipeline")
    forget_imported_definitions()

    with definition_scope(disabled, load=False, allowed=False) as outer:
        outcome = run_cleanup(dataset, approved_cleanup, token=CancelToken())
        assert current_scope() is outer

    assert seen == [outer]
    assert outcome.status == "failed"
    assert "feature definitions are not allowed here" in outcome.error
    assert not imported_definitions()


def test_cleanup_enters_a_scope_of_its_dataset(
    dataset: Dataset, approved_cleanup: Request, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _noting_scopes(monkeypatch, plan_module, "plan_pipeline")

    outcome = run_cleanup(dataset, approved_cleanup, token=CancelToken())

    (scope,) = seen
    assert scope is not None
    assert (scope.base_dir, scope.load, scope.allowed) == (
        dataset.base_dir,
        False,
        True,
    )
    assert approved_cleanup.definitions
    assert scope.pins == approved_cleanup.definitions
    assert outcome.status == "finished"
    assert current_scope() is None


def test_dataset_reconcile_enters_a_scope_of_its_dataset(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _noting_scopes(monkeypatch, reconcile_module, "identity_reconcilers")

    _ = dataset.reconcile(only=("features",))

    (scope,) = seen
    assert scope is not None
    assert (scope.base_dir, scope.load, scope.allowed) == (
        dataset.base_dir,
        False,
        True,
    )
    assert current_scope() is None


# --- a fit that an apply names ---------------------------------------------


def _fit_recipe(name: str) -> Recipe:
    """The fit of ``def:centered-distance`` as a recipe named *name*."""
    return named_recipe(_recipe(f"def:{APPLYING_NAME}"), name)


def _apply_recipe(fit: str) -> Recipe:
    """``def:centered-distance`` applying the fit run *fit* by ``model``."""
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "applying",
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{APPLYING_NAME}",
                    "inputs": ["tracks"],
                    "params": {"model": {"feature": APPLYING_STORAGE, "run_id": fit}},
                }
            ],
        }
    )


class _FitAndApply:
    """A fit, its apply and a superseded sibling fit of one definition.

    The fit covers ``g/s1`` and the sibling ``g/s2``. Each is written by the
    request of its own recipe when *recorded* is true, and by a bare run
    otherwise, which no request records.

    Attributes:
        dataset: The dataset that holds the three runs.
        fit: The fit's run id.
        sibling: The sibling fit's run id.
        apply_recipe: The recipe that applies the fit.
        apply: The apply's run id.
        digests: The digests of the recipes that wrote the fit and the sibling,
            empty unless *recorded*.
    """

    def __init__(self, tmp_path: Path, *, recorded: bool) -> None:
        self.dataset: Dataset = defined_dataset(
            tmp_path, {APPLYING_NAME: APPLYING_SOURCE}
        )
        self.digests: list[str] = []
        self.fit: str = self._fit_over("fit", ("g", "s1"), recorded)
        self.sibling: str = self._fit_over("sibling", ("g", "s2"), recorded)
        self.apply_recipe: Recipe = _apply_recipe(self.fit)
        self.apply: str = run_id_of(run_pipeline(self.dataset, self.apply_recipe), "d")
        assert len({self.fit, self.sibling, self.apply}) == 3
        forget_imported_definitions()

    def _fit_over(self, name: str, entry: tuple[str, str], recorded: bool) -> str:
        """The run id of a fit over *entry* alone, recorded or not."""
        scope = Scope(entries=[entry])
        if recorded:
            ran = run_pipeline(self.dataset, _fit_recipe(name), scope=scope)
            self.digests.append(ran.recipe_digest)
            return run_id_of(ran, "d")
        return fit_over(self.dataset, f"def:{APPLYING_NAME}", entry)


def test_a_definitions_model_is_a_field_that_may_name_a_run(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {APPLYING_NAME: APPLYING_SOURCE})
    forget_imported_definitions()

    with definition_scope(ds, load=False):
        assert "model" in run_reference_fields(f"def:{APPLYING_NAME}")

    assert not imported_definitions()


def test_cleanup_keeps_the_fit_an_apply_names_and_removes_its_sibling(
    tmp_path: Path,
) -> None:
    runs = _FitAndApply(tmp_path, recorded=False)

    cleanup = _cleanup(runs.dataset, runs.apply_recipe)

    assert reasons_by_run(cleanup) == {runs.fit: "read_by", runs.sibling: "superseded"}
    assert not imported_definitions()


def test_retirement_keeps_the_fit_a_kept_apply_names_and_removes_its_sibling(
    tmp_path: Path,
) -> None:
    runs = _FitAndApply(tmp_path, recorded=True)

    plan = plan_retirement(
        runs.dataset,
        runs.digests,
        [RetirementKeeper(recipe=runs.apply_recipe, scope=Scope())],
        LOOSE,
        "",
        now=LATER,
    )

    assert reasons_by_run(plan.cleanup) == {
        runs.fit: "read_by",
        runs.sibling: "superseded",
    }
    assert not imported_definitions()


# --- reconcile of a run that applies a fit -----------------------------------------


def _verdicts(dataset: Dataset) -> dict[str, tuple[str, str]]:
    """The verdict and the new id a dry-run reconcile reports for each feature run."""
    report = dataset.reconcile(only=("features",))
    return {
        finding.old_address: (finding.verdict, finding.new_address)
        for finding in report.findings
    }


def test_reconcile_reports_a_fit_and_its_apply_as_healthy(tmp_path: Path) -> None:
    runs = _FitAndApply(tmp_path, recorded=False)
    before = tree_snapshot(runs.dataset.base_dir)

    verdicts = _verdicts(runs.dataset)

    assert verdicts == {
        run_id: ("ok", run_id) for run_id in (runs.fit, runs.sibling, runs.apply)
    }
    assert tree_snapshot(runs.dataset.base_dir) == before


def _apply(dataset: Dataset, fit: str) -> Result:
    """Run ``def:centered-distance`` applying the fit run *fit* by ``model``."""
    model = {"feature": APPLYING_STORAGE, "run_id": fit}
    return run_feature(dataset, applying_instance(dataset, model))


@pytest.mark.parametrize("missed", [False, True], ids=["one-pass", "missed-pass"])
def test_reconcile_moves_an_apply_with_the_fit_it_names(
    tmp_path: Path, missed: bool
) -> None:
    """The apply gets the id that a run with the renamed fit gets.

    An apply that the first pass cannot read is moved by a second one.
    """
    ds = defined_dataset(tmp_path, {APPLYING_NAME: APPLYING_SOURCE})
    fit = fit_over(ds, f"def:{APPLYING_NAME}", ("g", "s1"))
    shifted = shift_feature_run(ds, APPLYING_STORAGE, fit)
    applied = _apply(ds, shifted.old_id).run_id
    assert applied is not None
    params = feature_run_root(ds, APPLYING_STORAGE, applied) / "params.json"

    if missed:
        _ = params.rename(tmp_path / "aside.json")
    report = ds.reconcile(apply=True, only=("features",))
    if missed:
        _ = (tmp_path / "aside.json").rename(params)
        report = ds.reconcile(apply=True, only=("features",))

    (moved,) = (each for each in report.findings if each.old_address == applied)
    assert moved.verdict == "identity_shift_relocatable", moved.reason
    again = _apply(ds, fit)
    assert (again.run_id, again.cache_hit) == (moved.new_address, True)


def _scaler_recipe() -> Recipe:
    """A built-in ``global-scaler`` fit and a second step that applies it by ``model``."""
    speed = {"step": "speed"}
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "scaled",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                },
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [speed],
                    "params": {"n_templates": 8},
                },
                {
                    "id": "scaler",
                    "type": "feature",
                    "feature": "global-scaler",
                    "inputs": [speed],
                    "params": {"templates": {"step": "templates"}},
                },
                {
                    "id": "applied",
                    "type": "feature",
                    "feature": "global-scaler",
                    "inputs": [speed],
                    "params": {"model": {"step": "scaler"}},
                },
            ],
        }
    )


def test_reconcile_keeps_the_ids_of_runs_that_apply_no_definition_fit(
    tmp_path: Path,
) -> None:
    """A fitting definition, one without a fit and a built-in given a ``model``."""
    ds = defined_dataset(
        tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE, APPLYING_NAME: APPLYING_SOURCE}
    )
    fit = fit_over(ds, f"def:{APPLYING_NAME}", ("g", "s1"))
    plain = _run_of(MINIMAL_NAME, MINIMAL_SOURCE, ds)
    done = run_pipeline(ds, _scaler_recipe())
    ran = [fit, plain, run_id_of(done, "scaler"), run_id_of(done, "applied")]

    verdicts = _verdicts(ds)

    assert {run_id: verdicts[run_id] for run_id in ran} == {
        run_id: ("ok", run_id) for run_id in ran
    }


# --- a definition whose params name a run ------------------------------------

REFERRED_DEFINITIONS: Final = {
    BOUTS_NAME: BOUTS_SOURCE,
    IN_BOUT_NAME: IN_BOUT_SOURCE,
    BOUT_TOTAL_NAME: BOUT_TOTAL_SOURCE,
}
"""A definition that writes bouts, and two whose params name a run of it."""


def _referred_dataset(tmp_path: Path) -> Dataset:
    return defined_dataset(tmp_path, REFERRED_DEFINITIONS)


def _built(ds: Dataset, name: str, params: dict[str, object]) -> Result:
    """Run ``def:<name>`` with *params*, as a recipe step builds it."""
    with definition_scope(ds, load=True):
        feature = build_feature(f"def:{name}", None, params)
    return run_feature(ds, feature, track=False)


def _naming(storage: str, run_id: str) -> dict[str, object]:
    return {"feature": storage, "run_id": run_id}


def _bouts_run(ds: Dataset, threshold: float = 5.0) -> str:
    run_id = _built(ds, BOUTS_NAME, {"threshold": threshold}).run_id
    assert run_id is not None
    return run_id


def _referring(ds: Dataset, name: str, referred: str, **params: object) -> Result:
    """Run ``def:<name>`` naming the run *referred* of ``bouts``."""
    bouts = _naming(BOUTS_STORAGE, referred)
    return _built(ds, name, {"bouts": bouts, **params})


def _referring_recipe(name: str, referred: str) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{name}",
                    "inputs": ["tracks"],
                    "params": {"bouts": _naming(BOUTS_STORAGE, referred)},
                }
            ],
        }
    )


class _Recorded(NamedTuple):
    """What a run records about itself and about the run that its params name."""

    referred: str
    resolved: list[str]
    references: list[str]
    cells: list[tuple[str, str]]
    """Each row's ``consumed_param_runs`` and ``output_digest``."""
    fit: bytes | None
    """The bytes of ``fit_scope.json``, ``None`` for a run without one."""


def _recorded(ds: Dataset, storage: str, run_id: str) -> _Recorded:
    root = feature_run_root(ds, storage, run_id)
    document = json.loads((root / "params.json").read_text(encoding="utf-8"))
    rows = feature_index(feature_index_path(ds, storage)).read()
    rows = rows[rows["run_id"] == run_id].sort_values("sequence")
    fit = root / "fit_scope.json"
    return _Recorded(
        document["_params"]["bouts"]["run_id"],
        [
            entry["run_id"]
            for entry in document["_resolved"]
            if entry["feature"] == BOUTS_STORAGE
        ],
        [
            entry["run_id"]
            for entry in document["_run_references"]
            if entry["field"] == "bouts"
        ],
        [
            (str(row["consumed_param_runs"]), str(row["output_digest"]))
            for _, row in rows.iterrows()
        ],
        fit.read_bytes() if fit.exists() else None,
    )


def _drifted(ds: Dataset, storage: str, run_id: str) -> list[tuple[str, str]]:
    """The entries of a run that a status read names as drifted, fit included."""
    params = read_linked_run_params(ds, storage, run_id).params
    drifted = list(drifted_entries(ds, storage, run_id, params))
    fit = fit_drift(ds, storage, run_id, params)
    if fit is not None and fit.drifted:
        drifted.extend(fit.moved)
    return drifted


def _definition_directory(ds: Dataset, name: str) -> Path:
    return ds.get_root(DEFINITIONS_ROOT) / name


def _moved_by_reconcile(
    ds: Dataset, name: str, runs: list[tuple[str, str]], *, missed: bool
) -> dict[str, str]:
    """Apply a reconcile and return the new id of each of *runs*.

    Under *missed*, the definition *name* is away for a first pass, which moves
    the referred run alone, and back for a second one.
    """
    if missed:
        aside = ds.base_dir.parent / "aside"
        _ = _definition_directory(ds, name).rename(aside)
        _ = ds.reconcile(apply=True, only=("features",))
        _ = aside.rename(_definition_directory(ds, name))
        for storage, run_id in runs:
            assert feature_run_root(ds, storage, run_id).is_dir()
            assert _drifted(ds, storage, run_id) == []
    report = ds.reconcile(apply=True, only=("features",))
    moved: dict[str, str] = {}
    for _, run_id in runs:
        (finding,) = (each for each in report.findings if each.old_address == run_id)
        assert finding.verdict == "identity_shift_relocatable", finding.reason
        moved[run_id] = finding.new_address
    return moved


@pytest.mark.parametrize("missed", [False, True], ids=["one-pass", "missed-pass"])
@pytest.mark.parametrize("name", [IN_BOUT_NAME, BOUT_TOTAL_NAME])
def test_reconcile_moves_a_definitions_run_with_the_run_its_params_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    canary: Path,
    name: str,
    missed: bool,
) -> None:
    ds = _referred_dataset(tmp_path)
    referred = _bouts_run(ds)
    old = shift_feature_run(ds, BOUTS_STORAGE, referred).old_id
    ran = _referring(ds, name, old)
    assert ran.run_id is not None
    before = _recorded(ds, ran.feature, ran.run_id)
    assert (before.referred, before.resolved, before.references) == (old, [old], [old])
    assert before.cells
    assert all(cell and digest for cell, digest in before.cells)
    assert (before.fit is not None) == (name == BOUT_TOTAL_NAME)
    fits = fits_noted(canary)
    forget_imported_definitions()

    moved = _moved_by_reconcile(ds, name, [(ran.feature, ran.run_id)], missed=missed)

    new = moved[ran.run_id]
    assert new != ran.run_id
    assert _recorded(ds, ran.feature, new) == before._replace(
        referred=referred, resolved=[referred], references=[referred]
    )
    assert_no_run_names_a_gone_directory(ds)
    (step,) = plan_pipeline(ds, _referring_recipe(name, referred)).steps
    assert (step.run_id, step.status, step.refit) == (new, "complete", None)
    assert list(step.drift) == []
    assert _drifted(ds, ran.feature, new) == []
    assert not imported_definitions()
    loaded = noting_loaded_entries(monkeypatch)

    again = _referring(ds, name, referred)

    assert (again.run_id, again.cache_hit, loaded) == (new, True, [])
    assert fits_noted(canary) == fits


@pytest.mark.parametrize("missed", [False, True], ids=["one-pass", "missed-pass"])
def test_reconcile_moves_a_fit_and_its_apply_that_name_the_same_run(
    tmp_path: Path, canary: Path, missed: bool
) -> None:
    ds = _referred_dataset(tmp_path)
    referred = _bouts_run(ds)
    old = shift_feature_run(ds, BOUTS_STORAGE, referred).old_id
    fitted = _referring(ds, BOUT_TOTAL_NAME, old)
    assert fitted.run_id is not None
    model = _naming(fitted.feature, fitted.run_id)
    applied = _referring(ds, BOUT_TOTAL_NAME, old, model=model)
    assert applied.run_id is not None
    assert applied.run_id != fitted.run_id
    assert fits_noted(canary) == 1

    moved = _moved_by_reconcile(
        ds,
        BOUT_TOTAL_NAME,
        [(fitted.feature, fitted.run_id), (applied.feature, applied.run_id)],
        missed=missed,
    )

    for run in (fitted, applied):
        record = _recorded(ds, run.feature, moved[str(run.run_id)])
        assert (record.referred, record.references) == (referred, [referred])
    assert_no_run_names_a_gone_directory(ds)
    fit_again = _referring(ds, BOUT_TOTAL_NAME, referred)
    model = _naming(fitted.feature, str(fit_again.run_id))
    apply_again = _referring(ds, BOUT_TOTAL_NAME, referred, model=model)
    assert (fit_again.run_id, fit_again.cache_hit) == (moved[fitted.run_id], True)
    assert (apply_again.run_id, apply_again.cache_hit) == (moved[applied.run_id], True)
    assert fits_noted(canary) == 1


def test_a_literal_id_that_reconcile_moved_away_is_refused_as_missing(
    tmp_path: Path,
) -> None:
    ds = _referred_dataset(tmp_path)
    referred = _bouts_run(ds)
    old = shift_feature_run(ds, BOUTS_STORAGE, referred).old_id
    ran = _referring(ds, IN_BOUT_NAME, old)
    assert ran.run_id is not None
    _ = _moved_by_reconcile(ds, IN_BOUT_NAME, [(ran.feature, ran.run_id)], missed=False)
    before = tree_snapshot(ds.get_root("features"))

    with pytest.raises(DefinitionReferenceMissing) as caught:
        _ = _referring(ds, IN_BOUT_NAME, old)

    assert caught.value.reason == "missing"
    assert tree_snapshot(ds.get_root("features")) == before


@pytest.mark.parametrize("params_lost", [False, True], ids=["params", "no-params"])
def test_cleanup_keeps_the_run_that_a_definitions_run_names(
    tmp_path: Path, params_lost: bool
) -> None:
    """A run of unknown params may name any run, as its sidecar declares."""
    ds = _referred_dataset(tmp_path)
    referred = _bouts_run(ds)
    other = _bouts_run(ds, 7.0)
    ran = _referring(ds, IN_BOUT_NAME, referred)
    if params_lost:
        root = feature_run_root(ds, IN_BOUT_STORAGE, str(ran.run_id))
        (root / "params.json").unlink()
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{BOUTS_NAME}",
                    "inputs": ["tracks"],
                    "params": {"threshold": 9.0},
                }
            ],
        }
    )
    forget_imported_definitions()

    cleanup = _cleanup(ds, recipe)

    assert reasons_by_run(cleanup) == {
        referred: "read_by",
        other: "read_by" if params_lost else "superseded",
    }
    assert not imported_definitions()


@pytest.mark.parametrize("settled", [False, True], ids=["rows", "settled"])
def test_verify_hands_a_fit_the_tables_that_its_run_was_handed(
    tmp_path: Path, canary: Path, settled: bool
) -> None:
    """A referred run that settled with no rows hands an empty map."""
    before_note = 'self._bouts = dependency_lookups.get("bouts") or {}\n'
    assert BOUT_TOTAL_SOURCE.count(before_note) == 1
    # The raw value, so that an empty map and a missing key differ.
    source = BOUT_TOTAL_SOURCE.replace(
        before_note,
        before_note
        + '        raw = dependency_lookups.get("bouts")\n'
        + '        _note("lookup " + repr(None if raw is None else sorted('
        + "(key, str(path)) for key, path in raw.items())))\n",
    )
    definitions = {BOUTS_NAME: BOUTS_SOURCE, BOUT_TOTAL_NAME: source}
    if settled:
        ds = make_dataset(tmp_path / "dataset")
        empty = "convert-trex.0.2-1111111111"
        add_tracks_variant(ds, empty, "s1", "s2", std_format="mosaic_v1")
        for sequence in ("s1", "s2"):
            empty_tracks_table(ds, empty, ("", sequence))
        for name, text in definitions.items():
            _ = define_feature(ds, name, text)
        referred = _bouts_run(ds)
        variant = "convert-trex.0.2-2222222222"
        add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    else:
        ds = defined_dataset(tmp_path, definitions)
        referred = _bouts_run(ds)
        variant = None
    recipe = _referring_recipe(BOUT_TOTAL_NAME, referred)
    _ = run_pipeline(ds, recipe, tracks_run_id=variant)

    def noted() -> list[str]:
        lines = canary.read_text().splitlines()
        return [line for line in lines if line.startswith("lookup ")]

    (run_lookup,) = set(noted())
    if settled:
        assert run_lookup == "lookup []"
    else:
        assert "s1.parquet" in run_lookup and "s2.parquet" in run_lookup
    _ = canary.write_text("")

    plan = plan_pipeline(ds, recipe, tracks_run_id=variant)
    (verdict,) = verify_plan(ds, plan).steps

    assert (verdict.status, verdict.role) == ("ok", "fit"), verdict.reason
    assert set(noted()) == {run_lookup}


def test_a_reader_of_the_earlier_sidecar_format_reads_no_run_of_a_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _referred_dataset(tmp_path)
    ran = _referring(ds, IN_BOUT_NAME, _bouts_run(ds))
    (sidecar,) = _definition_directory(ds, IN_BOUT_NAME).glob("*.json")
    monkeypatch.setattr(sidecar_module, "SIDECAR_FORMAT_VERSION", 5)
    refusal = (
        f"{sidecar} of the definition '{IN_BOUT_NAME}' was written in sidecar "
        "format version 6, newer than the version 5 this toolkit reads"
    )
    # An older reader is another process, which has read no sidecar.
    clear_definition_caches()
    forget_imported_definitions()
    before = tree_snapshot(ds.base_dir)

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = sidecar_module.read_sidecar(sidecar)
    verdict, reason = _finding_of(ds, str(ran.run_id))

    assert str(caught.value) == refusal
    assert verdict == "unresolvable_pre_provenance"
    assert refusal in reason
    assert tree_snapshot(ds.base_dir) == before
