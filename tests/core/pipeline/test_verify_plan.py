"""``verify_plan``: a finished recipe fitted again and compared with its stored runs.

The recipe is the classifier recipe of the held-out protocol, with an
``evaluate-labels`` step after its ``xgboost`` step. Each case runs it once and then
changes one stored thing, because a verification is only worth its name if it
fails when the stored answer is not the one the recipe produces.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pandas as pd
import pytest
from pydantic import TypeAdapter

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    load_request,
    plan_pipeline,
    run_pipeline,
)
from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.evaluate_labels import EvaluateLabels
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.pipeline.entry_task import stream_recording_part
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.series_context import StreamEvent, StreamedEntry
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    SeriesWindow,
)
from mosaic.core.pipeline.verify import (
    ScratchRefused,
    StepVerdict,
    UnknownStepsNamed,
    VerifyReport,
    verify_plan,
)
from mosaic.core.pipeline.verify import _Found, _walk  # pyright: ignore[reportPrivateUsage]
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    dataset_of_cameras,
    recipe_of,
    run_chain_of_camera,
    FIRST_VARIANT,
    FittingRevisionReader,
    add_tracks_table,
    assert_tree_unchanged,
    event_set,
    track_table,
    trex_step_variant,
    with_edited_modifier,
    write_revision,
    FilteredEchoWithOverlap,
    KeyedRows,
    declared_join_dataset,
    DividedRecording,
    WidthReader,
    divided_recording,
    record_compositions,
    write_signal_tracks,
    registered_features,
    add_tracks_variant,
    calms21_dataset,
    KEEP_AND_DROP,
    drifted_templates,
    joined_summaries,
    make_dataset,
    scored_classifier_recipe,
    scored_study,
    templates_recipe,
    tree_snapshot,
    verify_saves_without,
    with_step_scope,
)

VARIANT = "convert-trex.0.2-1111111111"
"""The tracks variant the refit fixtures' tables are of."""

ENTRIES = {"train": {"a": {"s1": 90, "s2": 90, "s3": 90}}}


@pytest.fixture(scope="module")
def built_study(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """The dataset the recipe has run over, built once and never handed to a test."""
    ds, _ = scored_study(tmp_path_factory.mktemp("built-study") / "study")
    return ds


@pytest.fixture
def study(built_study: Dataset, tmp_path: Path) -> Dataset:
    """A copy of the built dataset in the test's own directory, as a reader opens it.

    Each test changes its copy, so no test sees what another stored or deleted.
    """
    destination = tmp_path / "study"
    _ = shutil.copytree(built_study.base_dir, destination)
    return open_dataset(
        destination / built_study.manifest_path.name, ensure_roots=False
    )


def test_a_test_gets_its_own_copy_of_the_built_dataset(
    built_study: Dataset, study: Dataset, tmp_path: Path
) -> None:
    stored = _root(study, "score") / "metrics.json"
    original = stored.read_bytes()

    stored.write_text("{}")

    assert study.base_dir == tmp_path / "study"
    assert (_root(built_study, "score") / "metrics.json").read_bytes() == original
    assert verify_plan(built_study, _plan(built_study)).ok


def _plan(ds: Dataset) -> Plan:
    return plan_pipeline(ds, scored_classifier_recipe())


def _verdict(report: VerifyReport, step: str) -> StepVerdict:
    return next(verdict for verdict in report.steps if verdict.step == step)


def _root(ds: Dataset, step: str) -> Path:
    planned = _plan(ds).step(step)
    return ds.get_root("features") / planned.storage_name / str(planned.run_id)


def test_a_recipe_fitted_again_matches_what_it_stored(study: Dataset) -> None:
    report = verify_plan(study, _plan(study))

    assert report.ok
    clf = _verdict(report, "clf")
    assert (clf.role, clf.status, clf.tolerance) == ("fit", "ok", 0.0)
    assert clf.max_abs_diff == 0.0
    assert clf.argmax_agreement == 1.0
    assert clf.entries_checked == 3
    assert {state.file for state in clf.state} >= {"xgboost_model.joblib"}
    assert _verdict(report, "labeled").status == "ok"
    score = _verdict(report, "score")
    assert (score.role, score.status) == ("evaluation", "ok")
    assert score.reason == "scored the predictions of the new fit"
    assert report.verified == 3


def test_only_the_named_steps_are_fitted_again(study: Dataset) -> None:
    report = verify_plan(study, _plan(study), steps=["clf"])

    assert report.ok
    assert report.verified == 1
    assert _verdict(report, "clf").status == "ok"
    for step in ("labeled", "score"):
        skipped = _verdict(report, step)
        assert skipped.status == "skipped"
        assert skipped.reason == "it is not among the steps named"


def test_a_named_evaluation_scores_the_stored_predictions(study: Dataset) -> None:
    report = verify_plan(study, _plan(study), steps=["score"])

    score = _verdict(report, "score")
    assert (score.status, score.reason) == ("ok", "scored the stored predictions")
    assert _verdict(report, "clf").status == "skipped"


_THREADPOOLS = TypeAdapter(list[dict[str, JsonValue]])


def _thread_counts() -> list[tuple[str, int]]:
    """Each loaded BLAS or OpenMP library with the threads it may use now."""
    import threadpoolctl

    controller = threadpoolctl.ThreadpoolController()
    info = _THREADPOOLS.validate_python(controller.info())
    return [
        (str(lib["filepath"]), lib["num_threads"])
        for lib in info
        if isinstance(lib["num_threads"], int)
    ]


def test_each_step_is_fitted_with_its_threadpools_bounded_to_n_threads(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _thread_counts()
    if not before:
        pytest.skip("no threadpool library is loaded")
    seen: list[int] = []
    original = XgboostFeature.fit

    def spy(self: XgboostFeature, inputs: InputStream) -> None:
        seen.append(max(count for _, count in _thread_counts()))
        original(self, inputs)

    monkeypatch.setattr(XgboostFeature, "fit", spy)

    report = verify_plan(study, _plan(study), n_threads=1)

    assert report.ok
    assert seen
    assert set(seen) == {1}
    assert _thread_counts() == before


def _raising(_self: object, _inputs: InputStream) -> None:
    raise RuntimeError("the fit broke")


def test_a_fit_that_raises_is_an_error_of_the_fit_role(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(XgboostFeature, "fit", _raising)

    report = verify_plan(study, _plan(study), steps=["clf"])

    clf = _verdict(report, "clf")
    assert (clf.role, clf.status) == ("fit", "error")
    assert clf.reason == "RuntimeError: the fit broke"
    assert not report.ok


def test_an_evaluation_that_raises_is_an_error_of_the_evaluation_role(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EvaluateLabels, "fit", _raising)

    report = verify_plan(study, _plan(study), steps=["score"])

    score = _verdict(report, "score")
    assert (score.role, score.status) == ("evaluation", "error")
    assert score.reason == "RuntimeError: the fit broke"


def _requiring_a_bound_root(
    monkeypatch: pytest.MonkeyPatch, feature_class: type
) -> list[Path]:
    """Give *feature_class* a ``bind_run_root`` that its ``fit`` fails without.

    Returns the roots bound, in order.
    """
    bound: list[Path] = []
    fitted: Callable[..., None] = getattr(feature_class, "fit")

    def bind_run_root(_self: object, run_root: Path) -> None:
        bound.append(run_root)

    def fit(self: object, inputs: InputStream) -> None:
        if not bound:
            raise RuntimeError("fit ran with no run root bound")
        fitted(self, inputs)

    monkeypatch.setattr(feature_class, "bind_run_root", bind_run_root, raising=False)
    monkeypatch.setattr(feature_class, "fit", fit)
    return bound


def test_a_fit_verified_again_is_handed_the_scratch_state_as_its_run_root(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound = _requiring_a_bound_root(monkeypatch, XgboostFeature)
    scratch = tmp_path / "scratch"

    report = verify_plan(study, _plan(study), steps=["clf"], scratch=scratch)

    assert _verdict(report, "clf").status == "ok"
    assert bound == [scratch / "clf" / "state"]


def test_a_scoring_verified_again_is_handed_the_scratch_state_as_its_run_root(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bound = _requiring_a_bound_root(monkeypatch, EvaluateLabels)
    scratch = tmp_path / "scratch"

    report = verify_plan(study, _plan(study), steps=["score"], scratch=scratch)

    assert _verdict(report, "score").status == "ok"
    assert bound == [scratch / "score" / "state"]


PCA_STEPS: list[dict[str, JsonValue]] = [
    {
        "id": "tracks",
        "type": "op",
        "kind": "convert-tracks",
        "params": {"source_format": "calms21_npy"},
    },
    {
        "id": "pca-fit",
        "type": "feature",
        "feature": "pair-posedistance-pca",
        "inputs": ["tracks"],
        "tracks": {"step": "tracks"},
        "params": {"n_components": 2},
    },
    {
        "id": "pca",
        "type": "feature",
        "feature": "pair-posedistance-pca",
        "inputs": ["tracks"],
        "tracks": {"step": "tracks"},
        "params": {
            "n_components": 2,
            "model": {"step": "pca-fit", "pattern": "model.joblib"},
        },
    },
]


def _pca_recipe() -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "pca", "steps": PCA_STEPS}
    )


def test_a_pca_fit_is_verified_and_the_step_that_applies_it_fits_nothing(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "pca", ENTRIES, seed=11, n_classes=2)
    _ = run_pipeline(ds, _pca_recipe())
    opened = open_dataset(ds.manifest_path, ensure_roots=False)

    report = verify_plan(opened, plan_pipeline(opened, _pca_recipe()))

    fit = _verdict(report, "pca-fit")
    assert (fit.role, fit.status) == ("fit", "ok")
    applied = _verdict(report, "pca")
    assert (applied.status, applied.reason) == ("skipped", "it fits nothing")


def test_a_named_step_the_recipe_lacks_is_refused_by_name(study: Dataset) -> None:
    with pytest.raises(UnknownStepsNamed) as raised:
        _ = verify_plan(study, _plan(study), steps=["nope", "nada"])

    assert raised.value.steps == ("nada", "nope")


@pytest.mark.parametrize(
    ("cameras", "named", "verified"),
    [
        ({"s1": ["a", "b"], "s2": ["c"]}, "extract-templates", ["", "@a", "@b"]),
        ({"s1": ["a", "b"]}, "extract-templates", ["@a", "@b"]),
        ({"s1": ["a", "b"], "s2": ["c"]}, "extract-templates@a", ["@a"]),
    ],
)
def test_a_named_recipe_step_is_verified_for_each_camera(
    tmp_path: Path, cameras: dict[str, list[str]], named: str, verified: list[str]
) -> None:
    register_ops()
    entries = {("g", sequence): names for sequence, names in cameras.items()}
    ds = dataset_of_cameras(tmp_path / "ds", entries)
    for entry, names in entries.items():
        for camera in names if len(names) > 1 else [""]:
            _ = run_chain_of_camera(ds, entry, camera=camera)
    recipe = recipe_of(TREX_STEP, SPEED_OF_TREX_STEP, TEMPLATES_OF_SPEED_STEP)
    plan = plan_pipeline(ds, recipe, scope=Scope(entries=list(entries)))

    report = verify_plan(ds, plan, steps=[named])

    assert report.ok
    assert [found.step for found in report.steps if found.status == "ok"] == [
        f"extract-templates{camera}" for camera in verified
    ]


def test_a_fit_with_every_entry_left_out_is_skipped_and_is_no_missing_run(
    tmp_path: Path,
) -> None:
    register_ops()
    two, one = ("g", "s1"), ("g", "s2")
    ds = dataset_of_cameras(tmp_path / "ds", {two: ["a", "b"], one: ["x"]})
    for camera in ("a", "b"):
        _ = trex_step_variant(ds, two, camera=camera)
    _ = trex_step_variant(ds, one)
    recipe = recipe_of(
        {
            "id": "speed-angvel",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        TEMPLATES_OF_SPEED_STEP,
    )
    on_two = Scope(entries=[two])
    done = run_pipeline(ds, recipe, step_scopes={"extract-templates": on_two})
    request = load_request(ds.base_dir, done.request_id)

    report = verify_plan(ds, plan_pipeline(ds, recipe, request=request))

    assert (report.ok, report.unfinished) == (True, 0)
    skipped = _verdict(report, "extract-templates")
    assert (skipped.status, skipped.reason) == ("skipped", "it covers no entry")
    assert _verdict(report, "extract-templates@a").status == "ok"


def test_a_step_that_fits_nothing_is_skipped_with_the_reason(study: Dataset) -> None:
    report = verify_plan(study, _plan(study))

    for step in ("tracks", "labels", "heading", "pairs"):
        assert _verdict(report, step).status == "skipped"
    assert _verdict(report, "heading").reason == "it fits nothing"
    assert _verdict(report, "tracks").reason == "an op step is not fitted here"


def test_statistics_fit_nothing_however_they_get_their_states(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 90, "s2": 90}}}, seed=5, n_classes=3
    )
    statistics: dict[str, JsonValue] = {
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": "kmeans"}],
    }
    recipe = recipe_of(
        CONVERT_TRACKS_STEP,
        CONVERT_LABELS_STEP,
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "tracks"},
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "speed"}],
            "params": {"templates": {"step": "templates"}, "k": 2},
        },
        {
            **statistics,
            "id": "named",
            "params": {"labels": {"column": "cluster"}, "states": [0, 1]},
        },
        {**statistics, "id": "truth", "params": {"labels": {"step": "labels"}}},
        {**statistics, "id": "collected", "params": {"labels": {"column": "cluster"}}},
    )
    _ = run_pipeline(ds, recipe)

    report = verify_plan(ds, plan_pipeline(ds, recipe))

    for step in ("named", "truth", "collected"):
        verdict = _verdict(report, step)
        assert (verdict.status, verdict.reason) == ("skipped", "it fits nothing")


def test_a_drifted_fitting_step_is_still_verified(study: Dataset) -> None:
    """A drifted run is compared: superseded is not invalid."""
    clf = _plan(study).step("clf")
    index_path = feature_index_path(study, clf.storage_name)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    # The entry's input moved under the run: its row records another
    # composition than the one its input records now.
    rows.loc[rows["sequence"] == "s2", "consumed_tracks_composition"] = "before"
    rows.to_csv(index_path, index=False)
    plan = _plan(study)
    assert plan.step("clf").status == "complete-but-drifted"
    assert plan.step("clf").drift_work == (("train", "s2"),)

    report = verify_plan(study, plan)

    assert _verdict(report, "clf").status == "ok"


REFIT_REASON = (
    "its fit read inputs that have changed since, so a fit of the current inputs "
    "is not comparable: run the step to fit it again"
)


def test_a_fit_whose_inputs_changed_since_it_ran_is_skipped_and_not_ok(
    tmp_path: Path,
) -> None:
    ds = drifted_templates(tmp_path / "drifted", variant=VARIANT)
    opened = open_dataset(ds.manifest_path, ensure_roots=False)
    plan = plan_pipeline(opened, templates_recipe())
    assert plan.step("templates").refit is not None

    report = verify_plan(opened, plan)

    templates = _verdict(report, "templates")
    assert (templates.status, templates.reason) == ("skipped", REFIT_REASON)
    assert report.unfinished == 1
    assert report.verified == 0
    assert not report.ok


def test_a_fit_the_request_asks_to_fit_again_is_skipped_and_not_ok(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "fitted")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(ds, templates_recipe())
    opened = open_dataset(ds.manifest_path, ensure_roots=False)
    plan = plan_pipeline(opened, templates_recipe(), refit=["templates"])

    report = verify_plan(opened, plan)

    templates = _verdict(report, "templates")
    assert (templates.status, templates.reason) == ("skipped", REFIT_REASON)
    assert report.unfinished == 1
    assert not report.ok


def test_a_fit_with_unchanged_inputs_is_verified(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "fitted")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(ds, templates_recipe())
    opened = open_dataset(ds.manifest_path, ensure_roots=False)

    report = verify_plan(opened, plan_pipeline(opened, templates_recipe()))

    assert _verdict(report, "templates").status == "ok"
    assert report.unfinished == 0


def test_a_stored_output_that_was_changed_fails_and_names_the_entry(
    study: Dataset,
) -> None:
    [path] = sorted(_root(study, "clf").glob("train__s2*.parquet"))
    stored = pd.read_parquet(path)
    stored["prob_1"] = stored["prob_1"] + 0.01
    stored.to_parquet(path)

    report = verify_plan(study, _plan(study))

    assert not report.ok
    clf = _verdict(report, "clf")
    assert clf.status == "differs"
    assert clf.max_abs_diff == pytest.approx(0.01, abs=1e-6)
    assert [e.sequence for e in clf.entries if e.status == "differs"] == ["s2"]
    assert [e.sequence for e in clf.entries if e.status == "ok"] == ["s1", "s3"]


def test_a_value_inside_the_tolerance_still_fails_for_an_exact_feature(
    study: Dataset,
) -> None:
    [path] = sorted(_root(study, "clf").glob("train__s1*.parquet"))
    stored = pd.read_parquet(path)
    stored["prob_1"] = stored["prob_1"] + 1e-6
    stored.to_parquet(path)

    report = verify_plan(study, _plan(study), atol=1.0)

    assert _verdict(report, "clf").status == "differs"


def test_a_stored_score_that_was_changed_fails(study: Dataset) -> None:
    path = _root(study, "score") / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["macro_f1"] = metrics["macro_f1"] - 0.05
    _ = path.write_text(json.dumps(metrics))

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "differs"
    assert score.scores and score.scores[0].startswith(".macro_f1")
    assert _verdict(report, "clf").status == "ok"


def _stored_metrics(study: Dataset) -> tuple[Path, dict[str, object]]:
    path = _root(study, "score") / "metrics.json"
    return path, json.loads(path.read_text())


def test_a_stored_report_without_the_keys_a_later_version_added_is_verified(
    study: Dataset,
) -> None:
    """A run written before a report key existed is still vouched for, and the key is named."""
    path, metrics = _stored_metrics(study)
    added = [key for key in ("kappa", "bootstrap") if key in metrics]
    assert "kappa" in added
    for key in added:
        del metrics[key]
    _ = path.write_text(json.dumps(metrics))

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert (score.role, score.status) == ("evaluation", "ok")
    assert score.state
    assert score.state[0].status == "ok"
    for key in added:
        assert f".{key}" in score.state[0].detail
        assert f".{key}" in (score.reason or "")
    assert report.ok


def test_a_stored_report_without_a_new_key_still_fails_on_a_changed_score(
    study: Dataset,
) -> None:
    path, metrics = _stored_metrics(study)
    del metrics["kappa"]
    accuracy = metrics["accuracy"]
    assert isinstance(accuracy, float)
    metrics["accuracy"] = accuracy - 0.05
    _ = path.write_text(json.dumps(metrics))

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "differs"
    assert score.scores and score.scores[0].startswith(".accuracy")


def test_a_stored_report_with_a_key_the_fresh_report_lacks_is_a_mismatch(
    study: Dataset,
) -> None:
    path, metrics = _stored_metrics(study)
    metrics["unknown_key"] = 1.0
    _ = path.write_text(json.dumps(metrics))

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "differs"
    assert score.scores == [".: keys differ"]


def test_a_stored_report_that_records_the_new_key_is_compared_on_it(
    study: Dataset,
) -> None:
    path, metrics = _stored_metrics(study)
    assert isinstance(metrics["kappa"], float)
    metrics["kappa"] = metrics["kappa"] - 0.05
    _ = path.write_text(json.dumps(metrics))

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "differs"
    assert score.scores and score.scores[0].startswith(".kappa")


def test_a_stored_state_file_that_was_changed_fails(study: Dataset) -> None:
    path = _root(study, "clf") / "reports.json"
    reports = json.loads(path.read_text())
    reports["0"]["precision"] = 0.123
    _ = path.write_text(json.dumps(reports))

    report = verify_plan(study, _plan(study))

    clf = _verdict(report, "clf")
    assert clf.status == "differs"
    assert [s.file for s in clf.state if s.status == "differs"] == ["reports.json"]


CONFUSION = "confusion.parquet"
"""The table ``evaluate-labels`` declares beside its ``metrics.json``."""


def _states(verdict: StepVerdict) -> list[tuple[str, str]]:
    return [(state.file, state.status) for state in verdict.state]


def test_an_evaluation_is_verified_on_its_report_and_then_its_declared_table(
    study: Dataset,
) -> None:
    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "ok"
    assert _states(score) == [("metrics.json", "ok"), (CONFUSION, "ok")]
    assert report.ok


def test_a_stored_table_with_one_cell_changed_makes_the_evaluation_differ(
    study: Dataset,
) -> None:
    path = _root(study, "score") / CONFUSION
    stored = pd.read_parquet(path)
    counts = stored["predicted_0"].to_numpy(copy=True)
    counts[0] += 1
    stored["predicted_0"] = counts
    stored.to_parquet(path)

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "differs"
    assert _states(score) == [("metrics.json", "ok"), (CONFUSION, "differs")]
    assert score.state[1].max_abs_diff == 1.0
    assert not report.ok


def test_a_stored_run_without_the_declared_table_is_an_error_naming_the_stored_run(
    study: Dataset,
) -> None:
    (_root(study, "score") / CONFUSION).unlink()

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "error"
    assert score.reason == f"{CONFUSION} is missing from the stored run"
    assert not report.ok


def test_a_fit_that_saves_without_the_declared_table_is_an_error_naming_the_fit(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    verify_saves_without(monkeypatch, CONFUSION)

    report = verify_plan(study, _plan(study), steps=["score"])

    score = _verdict(report, "score")
    assert score.status == "error"
    assert score.reason == f"{CONFUSION} is missing from the new fit"


def test_a_stored_report_that_compares_nothing_beside_a_table_that_compares_is_ok(
    study: Dataset,
) -> None:
    _ = (_root(study, "score") / "metrics.json").write_text("{}")

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "ok"
    assert _states(score) == [("metrics.json", "unchecked"), (CONFUSION, "ok")]


def _predating_note(study: Dataset) -> str:
    """What a verification says of a report whose stored copy holds no key at all.

    The walk names at most eight keys, in the order the report writes them.
    """
    keys = list(json.loads((_root(study, "score") / "metrics.json").read_text()))
    named = "; ".join(f".{key}: the stored report predates it" for key in keys[:8])
    return f"not compared: {named}"


def test_a_stored_report_that_compares_nothing_is_an_error_when_no_table_is_declared(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EvaluateLabels, "run_tables", ())
    note = _predating_note(study)
    _ = (_root(study, "score") / "metrics.json").write_text("{}")

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "error"
    assert score.reason == f"nothing in metrics.json could be compared. {note}"
    assert score.state == []


def test_an_evaluation_is_an_error_when_neither_its_report_nor_its_table_compared_a_value(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = _predating_note(study)
    empty = pd.DataFrame()
    empty.to_parquet(_root(study, "score") / CONFUSION)
    _ = (_root(study, "score") / "metrics.json").write_text("{}")
    save_state = EvaluateLabels.save_state

    def saving_an_empty_table(self: EvaluateLabels, run_root: Path) -> None:
        save_state(self, run_root)
        empty.to_parquet(run_root / CONFUSION)

    monkeypatch.setattr(EvaluateLabels, "save_state", saving_an_empty_table)

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert score.status == "error"
    assert score.reason == (
        f"nothing in metrics.json, confusion.parquet could be compared. {note}"
    )
    assert score.state == []


def test_a_non_fitting_step_with_tables_and_no_report_is_verified_on_its_tables(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(EvaluateLabels, "report_file")

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert (score.role, score.status) == ("evaluation", "ok")
    assert _states(score) == [(CONFUSION, "ok")]
    assert score.scores == []


def test_a_step_whose_report_file_is_empty_is_verified_on_its_tables(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EvaluateLabels, "report_file", "")

    report = verify_plan(study, _plan(study))

    score = _verdict(report, "score")
    assert (score.role, score.status) == ("evaluation", "ok")
    assert _states(score) == [(CONFUSION, "ok")]
    assert score.scores == []


def test_the_dataset_is_left_as_it_was_and_the_fit_goes_to_the_scratch(
    study: Dataset, tmp_path: Path
) -> None:
    before = tree_snapshot(study.base_dir)
    scratch = tmp_path / "scratch"

    report = verify_plan(study, _plan(study), scratch=scratch)

    assert report.ok
    assert_tree_unchanged(study.base_dir, before)
    # A bundle in the scratch is proof that the step was fitted, not loaded.
    assert (scratch / "clf" / "state" / "xgboost_model.joblib").exists()


def test_a_scratch_directory_inside_the_dataset_is_refused(study: Dataset) -> None:
    with pytest.raises(ScratchRefused, match="inside the dataset"):
        _ = verify_plan(study, _plan(study), scratch=study.base_dir / "scratch")


def test_a_scratch_directory_holding_other_files_is_refused(
    study: Dataset, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _ = (scratch / "notes.txt").write_text("keep")

    with pytest.raises(ScratchRefused, match="holds other files"):
        _ = verify_plan(study, _plan(study), scratch=scratch)

    assert (scratch / "notes.txt").read_text() == "keep"


def test_a_scratch_directory_of_an_earlier_verification_is_cleared_and_reused(
    study: Dataset, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    _ = verify_plan(study, _plan(study), scratch=scratch)

    again = verify_plan(study, _plan(study), scratch=scratch)

    assert again.ok


def test_a_report_that_compared_nothing_is_not_ok_and_a_step_with_no_run_is_skipped(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "fresh", ENTRIES, seed=11, n_classes=2)
    _ = ds.convert_all_tracks()

    report = verify_plan(
        open_dataset(ds.manifest_path, ensure_roots=False),
        plan_pipeline(ds, scored_classifier_recipe(), refuse=False),
    )

    assert not report.ok
    assert report.verified == 0
    assert _verdict(report, "clf").status == "skipped"


def test_a_step_whose_stored_output_is_gone_is_not_vouched_for(study: Dataset) -> None:
    [path] = sorted(_root(study, "clf").glob("train__s1*.parquet"))
    path.unlink()

    report = verify_plan(study, _plan(study))

    assert not report.ok
    clf = _verdict(report, "clf")
    assert clf.status == "skipped"
    assert "no complete run" in clf.reason


def test_a_run_whose_outputs_are_all_gone_does_not_pass(study: Dataset) -> None:
    for path in _root(study, "clf").glob("train__*.parquet"):
        path.unlink()

    report = verify_plan(study, _plan(study))

    assert not report.ok
    assert _verdict(report, "clf").status == "skipped"


@pytest.mark.parametrize(
    ("stored", "fresh"),
    [
        (0.5, "abc"),
        (0.5, None),
        ({"a": 1}, [1]),
        ([1], {"a": 1}),
        ({"f1": 0.9}, {"f1": None}),
        ({"f1": None}, {"f1": 0.9}),
        ({"f1": "x"}, {"f1": 0.9}),
        (1.0, True),
    ],
)
def test_two_values_of_different_kinds_are_a_mismatch(
    stored: object, fresh: object
) -> None:
    found = _Found()

    _walk(stored, fresh, "", found, exact_models=True)

    assert not found.within(1.0)
    assert found.mismatches


def test_an_object_it_cannot_read_and_a_value_too_deep_are_named_not_passed() -> None:
    class Opaque:
        __slots__ = ("x",)

    deep: object = 1.0
    for _ in range(10):
        deep = {"k": deep}
    found = _Found()

    _walk(Opaque(), Opaque(), "", found, exact_models=True)
    _walk(deep, deep, "", found, exact_models=True)

    assert found.compared == 0
    assert len(found.unchecked) == 2
    assert "Opaque" in found.unchecked[0]
    assert "deeper" in found.unchecked[1]


def test_equal_values_count_as_compared() -> None:
    found = _Found()

    _walk(
        {"f1": 0.9, "name": "a", "w": [1, 2]},
        {"f1": 0.9, "name": "a", "w": [1, 2]},
        "",
        found,
        exact_models=True,
    )

    assert found.within(0.0)
    assert found.compared == 4


def test_a_model_that_will_not_serialize_is_unchecked_and_not_counted() -> None:
    class Unserializable:
        def save_raw(self, raw_format: str) -> bytes:
            raise RuntimeError(raw_format)

    found = _Found()

    _walk(Unserializable(), Unserializable(), "model", found, exact_models=True)

    assert found.compared == 0
    assert found.within(0.0)
    assert found.unchecked == ["model: the model would not serialize"]


def _joined_templates_recipe() -> Recipe:
    """``extract-templates`` and ``global-scaler`` over a declared join of two summaries.

    The second summary has no row for the last bin, which the declaration keeps
    with its column null.
    """
    templates: dict[str, JsonValue] = {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "params": {"n_templates": 2},
    }
    scaler: dict[str, JsonValue] = {
        "id": "scaler",
        "type": "feature",
        "feature": "global-scaler",
        "params": {"templates": {"step": "templates", "pattern": "templates.parquet"}},
    }
    return Recipe.model_validate(
        joined_summaries(
            templates, scaler, join=KEEP_AND_DROP, second_filter="time < 0.9"
        )
    )


def test_a_fit_over_a_declared_join_is_verified_on_the_run_it_stored(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "joined")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", n_rows=40, std_format="mosaic_v1")
    recipe = _joined_templates_recipe()
    done = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in done.outcomes] == ["ran"] * 4
    opened = open_dataset(ds.manifest_path, ensure_roots=False)

    report = verify_plan(opened, plan_pipeline(opened, recipe))

    for step in ("templates", "scaler"):
        verdict = _verdict(report, step)
        assert (verdict.role, verdict.status) == ("fit", "ok"), verdict.reason


class _FitsOverlapEcho(FilteredEchoWithOverlap):
    """A fitting ``as-input`` consumer that accepts overlap and counts the table it gets."""

    name = "test-fits-overlap-echo"
    fits = True

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return False


def test_an_overlapped_fit_over_a_declared_join_reads_no_context_from_a_neighbor_one_input_lacks(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2", "s3", continuous=True)
    middle = Scope(entries=[("g", "s2")])
    rows = {"type": "feature", "feature": KeyedRows.name, "inputs": ["tracks"]}
    recipe = Recipe.model_validate(
        {
            "steps": [
                {**rows, "id": "x", "params": {"column": "a"}},
                {
                    **rows,
                    "id": "y",
                    "params": {"column": "b", "skip": {"s2": [8]}},
                },
                {
                    "id": "fit",
                    "type": "feature",
                    "feature": _FitsOverlapEcho.name,
                    "inputs": [{"step": "x"}, {"step": "y"}],
                    "run": {"overlap_frames": 2, "join": {"missing": "keep"}},
                },
            ]
        }
    )
    scopes = {"y": middle, "fit": middle}
    with registered_features(KeyedRows, _FitsOverlapEcho):
        done = run_pipeline(ds, recipe, step_scopes=scopes)
        assert [outcome.state for outcome in done.outcomes] == ["ran"] * 3
        opened = open_dataset(ds.manifest_path, ensure_roots=False)

        report = verify_plan(opened, plan_pipeline(opened, recipe, step_scopes=scopes))

    verdict = _verdict(report, "fit")
    assert (verdict.role, verdict.status) == ("fit", "ok"), verdict.reason
    assert verdict.entries_checked == 1


def _recording_arhmm_recipe() -> Recipe:
    """A signal derived from the tracks and an AR-HMM fitted across the recording."""
    return Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "signal",
                    "type": "feature",
                    "feature": "derive-columns",
                    "inputs": ["tracks"],
                    "params": {
                        "columns": [
                            {"name": "u", "expr": "X * 2"},
                            {"name": "v", "expr": "Y * 2"},
                        ]
                    },
                },
                {
                    "id": "arhmm",
                    "type": "feature",
                    "feature": "arhmm",
                    "inputs": [{"step": "signal"}],
                    "params": {
                        "series": "recording",
                        "columns": ["u", "v"],
                        "n_states": 3,
                        "n_iter": 5,
                        "backend": "numpy",
                    },
                },
            ]
        }
    )


def _recording_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DividedRecording, Recipe]:
    """Run the recording AR-HMM recipe over four members with a gap before the third."""
    recording = divided_recording(
        tmp_path / "recording",
        monkeypatch,
        members=4,
        total_rows=120,
        n_ids=2,
        breaks_before=(2,),
    )
    write_signal_tracks(recording)
    _ = record_compositions(recording)
    recipe = _recording_arhmm_recipe()
    done = run_pipeline(recording.ds, recipe)
    assert [outcome.state for outcome in done.outcomes] == ["ran"] * 2
    return recording, recipe


def _stored_output(recording: DividedRecording, recipe: Recipe, sequence: str) -> Path:
    """The file of the stored AR-HMM output of the member named *sequence*."""
    planned = plan_pipeline(recording.ds, recipe).step("arhmm")
    run_root = (
        recording.ds.get_root("features") / planned.storage_name / str(planned.run_id)
    )
    [path] = sorted(run_root.glob(f"{recording.group}__{sequence}*.parquet"))
    return path


def test_a_fit_across_a_recording_refits_to_the_state_and_outputs_it_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert (verdict.role, verdict.status) == ("fit", "ok"), verdict.reason
    assert [(state.file, state.status) for state in verdict.state] == [
        ("arhmm_model.joblib", "ok")
    ]
    assert verdict.entries_checked == 4
    assert [(e.sequence, e.status) for e in verdict.entries] == [
        (sequence, "ok") for sequence in recording.sequences
    ]
    assert all(e.n_rows > 0 for e in verdict.entries)
    assert verdict.max_abs_diff == 0.0
    assert "state alone" not in verdict.reason
    assert report.ok


def test_one_changed_syllable_of_a_recording_fit_names_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)
    path = _stored_output(recording, recipe, "s02")
    stored = pd.read_parquet(path)
    stored.loc[stored.index[0], "syllable"] += 1
    stored.to_parquet(path)

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert not report.ok
    assert verdict.status == "differs"
    assert [e.sequence for e in verdict.entries if e.status == "differs"] == ["s02"]
    assert [e.sequence for e in verdict.entries if e.status == "ok"] == [
        "s00",
        "s01",
        "s03",
    ]
    assert [state.status for state in verdict.state] == ["ok"]


def test_a_recording_fit_whose_stored_output_is_missing_for_an_entry_is_not_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)
    _stored_output(recording, recipe, "s01").unlink()

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert not report.ok
    assert verdict.status == "skipped"
    assert "no complete run" in verdict.reason
    assert report.unfinished == 1


def test_a_recording_fit_whose_stored_file_is_gone_after_the_plan_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)
    gone = (recording.group, "s01")
    held = {
        (recording.group, sequence): _stored_output(recording, recipe, sequence)
        for sequence in recording.sequences
        if sequence != "s01"
    }

    def without_s01(
        ds: Dataset, storage: str, run_id: str
    ) -> tuple[dict[tuple[str, str], Path], set[tuple[str, str]]]:
        return held, {gone}

    monkeypatch.setattr("mosaic.core.pipeline.verify._stored_outputs", without_s01)

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert verdict.status == "differs"
    found = {e.sequence: e.detail for e in verdict.entries if e.status == "differs"}
    assert found == {"s01": "the index records this output but its file is missing"}


def _with_rows_beyond_the_entry[**P](
    stream: Callable[P, Iterator[StreamEvent]],
) -> Callable[P, Iterator[StreamEvent]]:
    """Wrap *stream* so each entry it decodes also holds rows far past its frames."""

    def padded(*args: P.args, **kwargs: P.kwargs) -> Iterator[StreamEvent]:
        for event in stream(*args, **kwargs):
            if isinstance(event, StreamedEntry):
                beyond = event.output.assign(frame=event.output["frame"] + 100_000)
                longer = pd.concat([event.output, beyond], ignore_index=True)
                event = replace(event, output=longer)
            yield event

    return padded


def test_the_rows_a_decoded_run_holds_beyond_an_entry_are_trimmed_as_the_run_trims_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "mosaic.core.pipeline.verify.stream_recording_part",
        _with_rows_beyond_the_entry(stream_recording_part),
    )

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert (verdict.status, verdict.entries_checked) == ("ok", 4), verdict.reason


def test_a_decode_that_fails_for_a_stored_entry_makes_it_differ_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)

    def refuse(self: ArHmmFeature, df: pd.DataFrame, window: SeriesWindow) -> NoReturn:
        raise RuntimeError("decode refused")

    monkeypatch.setattr(ArHmmFeature, "apply_window", refuse)

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    assert not report.ok
    assert verdict.status == "differs"
    assert {e.status for e in verdict.entries} == {"differs"}
    assert all("decode refused" in e.detail for e in verdict.entries)


def test_an_input_that_now_holds_no_rows_for_a_stored_entry_makes_it_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, recipe = _recording_fit(tmp_path, monkeypatch)
    planned = plan_pipeline(recording.ds, recipe).step("signal")
    root = (
        recording.ds.get_root("features") / planned.storage_name / str(planned.run_id)
    )
    [path] = sorted(root.glob(f"{recording.group}__s01*.parquet"))
    pd.read_parquet(path).iloc[:0].to_parquet(path)

    report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))

    verdict = _verdict(report, "arhmm")
    differing = {e.sequence: e.detail for e in verdict.entries if e.status == "differs"}
    assert "s01" in differing
    assert "no rows" in differing["s01"]


class _FittingWidthReader(WidthReader):
    """A fitting stand-in that reads a width of members around each entry."""

    name = "test-fitting-width-reader"
    fits = True

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return False


def test_a_fit_whose_context_is_a_width_is_verified_on_each_entry_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = divided_recording(
        tmp_path / "recording", monkeypatch, members=4, total_rows=120, n_ids=2
    )
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "wide",
                    "type": "feature",
                    "feature": _FittingWidthReader.name,
                    "inputs": ["tracks"],
                    "params": {"series": "recording", "width": 4},
                }
            ]
        }
    )
    with registered_features(_FittingWidthReader):
        done = run_pipeline(recording.ds, recipe)
        assert [outcome.state for outcome in done.outcomes] == ["ran"]
        planned = plan_pipeline(recording.ds, recipe).step("wide")
        run_root = (
            recording.ds.get_root("features")
            / planned.storage_name
            / str(planned.run_id)
        )
        [path] = sorted(run_root.glob(f"{recording.group}__s01*.parquet"))
        report = verify_plan(recording.ds, plan_pipeline(recording.ds, recipe))
        untouched = _verdict(report, "wide")
        stored = pd.read_parquet(path)
        stored["window_first"] = stored["window_first"] + 1
        stored.to_parquet(path)
        tampered = _verdict(
            verify_plan(recording.ds, plan_pipeline(recording.ds, recipe)), "wide"
        )

    assert (untouched.role, untouched.status) == ("fit", "ok"), untouched.reason
    assert untouched.entries_checked == 4
    assert tampered.status == "differs"
    assert [e.sequence for e in tampered.entries if e.status == "differs"] == ["s01"]


def test_a_fit_that_read_a_scoring_revision_is_verified_against_that_revision(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "scored")
    first, second = ("", "day1-cage3"), ("g1", "day2-cage1")
    add_tracks_variant(ds, FIRST_VARIANT, first[1], std_format="mosaic_v1")
    add_tracks_table(ds, FIRST_VARIANT, track_table(*second), std_format="mosaic_v1")
    _ = write_revision(ds, "7", event_set(sequences=2))
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "read",
                    "type": "feature",
                    "feature": FittingRevisionReader.name,
                    "inputs": ["tracks"],
                    "params": {"labels": {"revisions": [{"key": "7"}]}},
                }
            ]
        }
    )
    with registered_features(FittingRevisionReader):
        ran = run_pipeline(ds, recipe)
        assert [outcome.state for outcome in ran.outcomes] == ["ran"]
        _ = write_revision(ds, "7", with_edited_modifier(event_set(sequences=2)))
        plan = plan_pipeline(ds, recipe)
        report = verify_plan(ds, plan)

    assert plan.scorings_read == {"7": 2}
    assert plan.step("read").run_id == ran.outcomes[0].run_id
    verdict = _verdict(report, "read")
    assert (verdict.role, verdict.status) == ("fit", "ok"), verdict.reason
    assert [diff.status for diff in verdict.state] == ["ok"]


# --- a recipe scope ------------------------------------------------------------------

_TWO_GROUPS = {"train": {"a": {"s1": 90, "s2": 90}}, "other": {"a": {"s3": 90}}}


def _verified_with_a_recipe_scope(
    path: Path, step_scopes: dict[str, Scope] | None
) -> tuple[VerifyReport, frozenset[tuple[str, str]]]:
    """A recipe whose fit is scoped to ``train``, run and verified with *step_scopes*.

    Returns:
        The report, and the entries the fit was planned over.
    """
    ds = calms21_dataset(path, _TWO_GROUPS, seed=11, n_classes=2)
    ds.set_splits("train", ["train"])
    recipe = with_step_scope(
        scored_classifier_recipe(), "labeled", {"roles": ["train"]}
    )
    _ = run_pipeline(ds, recipe, step_scopes=step_scopes)
    opened = open_dataset(ds.manifest_path, ensure_roots=False)
    plan = plan_pipeline(opened, recipe, step_scopes=step_scopes)
    return verify_plan(opened, plan), plan.step("labeled").coverage.target


def test_a_recipe_scope_is_verified_without_flags(tmp_path: Path) -> None:
    report, fitted = _verified_with_a_recipe_scope(tmp_path / "ds", None)

    assert (report.ok, report.verified) == (True, 3)
    assert fitted == {("train", "s1"), ("train", "s2")}


@pytest.mark.parametrize(
    ("given", "entries"),
    [
        (Scope(groups=["other"]), {("other", "s3")}),
        (Scope(), {("train", "s1"), ("train", "s2"), ("other", "s3")}),
    ],
    ids=["replaced", "removed"],
)
def test_a_replaced_recipe_scope_is_verified_over_the_callers_entries(
    tmp_path: Path, given: Scope, entries: set[tuple[str, str]]
) -> None:
    report, fitted = _verified_with_a_recipe_scope(tmp_path / "ds", {"labeled": given})

    assert (report.ok, report.verified) == (True, 3)
    assert fitted == entries
