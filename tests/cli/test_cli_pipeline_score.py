"""``mosaic pipeline score``: a finished recipe scored on held-out data added afterwards.

The study holds the ``train`` group only. A recipe was run on it with its
fitting step scoped to that group, and the held-out file is added to a copy.
What the command promises is that adding the file moves no run id, so the
classifier it scores is the one the study holds.
"""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.behavior.feature_library.evaluate_labels import EvaluateLabels
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.cli import app
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.evaluation import EvaluationReport
from mosaic.core.pipeline.graph import (
    Recipe,
    ScoreAnswers,
    ScoreProtocol,
    plan_pipeline,
    read_recipe,
    run_pipeline,
)
from mosaic.core.pipeline.graph import score as score_module
from mosaic.core.pipeline.graph.score import (
    EVALUATION_PREFIX,
    SCORES_JSON,
    SCORES_TXT,
    md5_of_file,
)
from mosaic.core.pipeline.dataset_lock import (
    dataset_lock_holders_path,
    shared_dataset_lock,
)
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.index_lock import index_lock
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.core.selections import save_selection
from tests.helpers import (
    add_recorded_variant,
    assert_tree_unchanged,
    calms21_dataset,
    camera_clips,
    classifier_recipe,
    index_locked_out,
    read_string_golden,
    regenerate_command,
    scored_camera_recipe,
    scored_camera_study,
    tag_table,
    tree_snapshot,
    updating_golden,
    with_step_scope,
    write_calms21_npy,
    write_golden,
    write_media_index,
    write_tags,
)

runner = CliRunner()

TRAIN = Scope(groups=["train"])
SCOPES = {"labeled": TRAIN}
HELDOUT_SEQUENCES = {"a": {"t1": 90, "t2": 90}}
PROTOCOL = ["--perspective", "0", "--average-over", "0", "--average-over", "1"]


def _study(base: Path, *, test_inside: bool = False) -> Dataset:
    """A dataset holding the ``train`` group, and optionally a ``test`` group too."""
    files = {"train": {"a": {"s1": 90, "s2": 90, "s3": 90}}}
    if test_inside:
        files["test"] = HELDOUT_SEQUENCES
    return calms21_dataset(base, files, seed=11, n_classes=2)


@pytest.fixture
def study(tmp_path: Path) -> Dataset:
    """The study, with the two-seed classifier recipe run over the training group."""
    ds = _study(tmp_path / "study")
    _ = run_pipeline(ds, classifier_recipe("clf_a", "clf_b"), step_scopes=SCOPES)
    return ds


@pytest.fixture
def heldout(tmp_path: Path) -> Path:
    """The held-out file, outside the study."""
    path = tmp_path / "heldout" / "test.npy"
    write_calms21_npy(path, HELDOUT_SEQUENCES, seed=29, n_classes=2)
    return path


def _write(tmp_path: Path, recipe: Recipe, models: dict[str, list[str]]) -> list[str]:
    """The recipe and answers files, as ``score`` arguments."""
    recipe_file = tmp_path / "recipe.json"
    _ = recipe_file.write_text(recipe.model_dump_json(), encoding="utf-8")
    answers_file = tmp_path / "answers.json"
    _ = answers_file.write_text(json.dumps({"models": models}), encoding="utf-8")
    return ["--recipe", f"@{recipe_file}", "--answers", str(answers_file)]


def _score(
    study: Dataset,
    tmp_path: Path,
    *flags: str,
    recipe: Recipe | None = None,
    models: dict[str, list[str]] | None = None,
    scopes: bool = True,
    as_json: bool = True,
) -> Any:
    """Invoke ``pipeline score``, with ``--json`` by default, and return the click result."""
    arguments = [
        "pipeline",
        "score",
        "--manifest",
        str(study.manifest_path),
        *_write(
            tmp_path,
            recipe or classifier_recipe("clf_a", "clf_b"),
            models or {"final": ["clf_a", "clf_b"]},
        ),
        *PROTOCOL,
        *(["--step-scope", 'labeled={"groups": ["train"]}'] if scopes else []),
        *flags,
        *(["--json"] if as_json else []),
    ]
    return runner.invoke(app, arguments)


def test_a_held_out_file_is_scored_on_a_copy_and_the_study_is_left_alone(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    before = tree_snapshot(study.base_dir)

    result = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        "--src-format",
        "calms21_npy",
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--expect-md5",
        md5_of_file(heldout),
        "--out",
        str(out),
    )

    assert result.exit_code == 0, result.stderr
    assert_tree_unchanged(study.base_dir, before)
    report = json.loads(result.stdout)
    assert report["moved"] == []
    assert report["heldout_scope"] == {"groups": ["test"]}
    assert report["heldout_entries"] == 2
    [model] = report["models"]
    assert model["name"] == "final"
    assert [member["step"] for member in model["members"]] == ["clf_a", "clf_b"]
    for member in model["members"]:
        assert member["n_scored"] > 0
        assert 0.0 <= member["macro_f1"] <= 1.0
    assert model["macro_f1_sd"] is not None
    assert "mean ± sd" in report["table"]
    # One group holds every entry, so its pooled counts are the report's.
    for member in model["members"]:
        assert set(member["per_group"]) == {"test"}
        assert member["per_group"]["test"]["macro_f1"] == member["macro_f1"]
        assert member["per_group"]["test"]["n_scored"] == member["n_scored"]
    assert json.loads((out / SCORES_JSON).read_text())["models"] == report["models"]
    assert "[final]" in (out / SCORES_TXT).read_text()
    assert not (study.base_dir / SCORES_JSON).exists()


HELD = ["--multi-sequences-per-file", "--group-from", "filename"]


def test_a_step_scope_naming_a_selection_scores_as_the_recipe_ran(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    _ = save_selection(
        study, "training", [("train", "s1"), ("train", "s2"), ("train", "s3")]
    )

    result = _score(
        study,
        tmp_path,
        "--step-scope",
        'labeled={"selection": "training"}',
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(tmp_path / "scored"),
        scopes=False,
    )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["moved"] == []


def test_a_step_scope_naming_a_missing_selection_is_refused(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    result = _score(
        study,
        tmp_path,
        "--step-scope",
        'labeled={"selection": "nope"}',
        "--heldout",
        str(heldout),
        "--out",
        str(tmp_path / "scored"),
        scopes=False,
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout)["reason"] == "selection_not_found"
    assert not (tmp_path / "scored").exists()


def _evaluation_params(out: Path) -> dict[str, Any]:
    """The params of the first ``evaluate-labels`` step of the scoring recipe."""
    recipe = json.loads((out / "scoring" / "scoring-recipe.json").read_text())
    [first, *_] = [s for s in recipe["steps"] if s["id"].startswith("test__")]
    return first["params"]


def _stored_report(out: Path, study: Dataset, run_id: str) -> EvaluationReport:
    """The ``metrics.json`` that the evaluation run *run_id* wrote into the copy."""
    copy = open_dataset(out / study.manifest_path.name)
    [path] = copy.get_root("features").glob(f"*/{run_id}/metrics.json")
    return EvaluationReport.model_validate_json(path.read_text())


def test_the_scores_carry_cohens_kappa_and_no_interval_without_a_bootstrap(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"

    result = _score(
        study, tmp_path, "--heldout", str(heldout), *HELD, "--out", str(out)
    )

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    [model] = report["models"]
    kappas = [member["kappa"] for member in model["members"]]
    for member in model["members"]:
        stored = _stored_report(out, study, member["run_id"])
        assert member["kappa"] == stored.kappa
        assert member["bootstrap"] is None
        assert member["per_group"]["test"]["kappa"] == member["kappa"]
    assert model["kappa_mean"] == pytest.approx(statistics.mean(kappas))
    assert model["kappa_sd"] == pytest.approx(statistics.stdev(kappas))
    [mean_row] = [
        line for line in report["table"].splitlines() if line.startswith("mean ± sd")
    ]
    macro_cell = f"{model['macro_f1_mean']:.4f}±{model['macro_f1_sd']:.4f}"
    kappa_cell = f"{model['kappa_mean']:.4f}±{model['kappa_sd']:.4f}"
    assert mean_row.removeprefix("mean ± sd").split()[:2] == [macro_cell, kappa_cell]
    [header, *_] = report["table"].splitlines()[1:]
    assert header.split()[:4] == ["model", "step", "macro", "F1"]
    assert "kappa" in header
    assert header.index("macro F1") < header.index("kappa")
    assert "interval" not in report["table"]
    assert {"bootstrap", "bootstrap_seed", "bootstrap_confidence"}.isdisjoint(
        _evaluation_params(out)
    )


def test_a_bootstrap_is_passed_to_the_evaluations_and_shown_in_the_table(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    plain = _score(
        study, tmp_path, "--heldout", str(heldout), *HELD, "--out", str(tmp_path / "p")
    )
    assert plain.exit_code == 0, plain.stderr

    result = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        *HELD,
        "--bootstrap",
        "50",
        "--bootstrap-seed",
        "3",
        "--bootstrap-confidence",
        "0.9",
        "--out",
        str(out),
    )

    assert result.exit_code == 0, result.stderr
    assert _evaluation_params(out) | {
        "bootstrap": 50,
        "bootstrap_seed": 3,
        "bootstrap_confidence": 0.9,
    } == _evaluation_params(out)
    report = json.loads(result.stdout)
    [model] = report["models"]
    for member in model["members"]:
        stored = _stored_report(out, study, member["run_id"])
        assert stored.bootstrap is not None
        assert stored.bootstrap.n_boot == 50
        assert stored.bootstrap.random_state == 3
        assert stored.bootstrap.confidence == 0.9
        assert member["bootstrap"] == stored.bootstrap.model_dump(mode="json")
        interval = stored.bootstrap.macro_f1
        assert f"[{interval.lower:.4f}, {interval.upper:.4f}]" in report["table"]
    [header, *_] = report["table"].splitlines()[1:]
    assert "macro F1 interval" in header
    assert "kappa" in header
    plain_ids = {m["run_id"] for m in json.loads(plain.stdout)["models"][0]["members"]}
    assert plain_ids.isdisjoint(m["run_id"] for m in model["members"])


def test_every_held_out_group_is_scored_from_its_pooled_counts(
    study: Dataset, tmp_path: Path
) -> None:
    folder = tmp_path / "held"
    write_calms21_npy(
        folder / "test1.npy", {"a": {"t1": 120, "t2": 40}}, seed=29, n_classes=2
    )
    write_calms21_npy(folder / "test2.npy", {"a": {"t3": 90}}, seed=31, n_classes=2)

    result = _score(
        study,
        tmp_path,
        "--heldout",
        str(folder),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(tmp_path / "scored"),
    )

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    [model] = report["models"]
    for member in model["members"]:
        groups = member["per_group"]
        assert set(groups) == {"test1", "test2"}
        assert groups["test1"]["n_entries"] == 2
        assert groups["test2"]["n_entries"] == 1
        assert (
            groups["test1"]["n_scored"] + groups["test2"]["n_scored"]
            == (member["n_scored"])
        )
        assert set(groups["test1"]["per_class_f1"]) == set(member["per_class_f1"])
    assert "by group" in report["table"]
    assert "test1" in report["table"]


GOLDEN_REPORT = "pipeline_score_report.json"


def _pinned_files(out: Path) -> dict[str, str]:
    """The text of each report file, less what names the machine, the run or a version."""
    report = json.loads((out / SCORES_JSON).read_text())
    named = {
        str(out): "<out>",
        report["request_id"]: "<request>",
        report["plan_fingerprint"]: "<fingerprint>",
        **{
            record["run_id"]: f"<run of {step}>"
            for step, record in report["steps_before"].items()
        },
        **{
            member["run_id"]: f"<run of {member['evaluation']}>"
            for model in report["models"]
            for member in model["members"]
        },
    }
    files = {name: (out / name).read_text() for name in (SCORES_JSON, SCORES_TXT)}
    for found, placeholder in named.items():
        files = {name: text.replace(found, placeholder) for name, text in files.items()}
    return files


def test_the_report_files_of_a_recipe_without_cameras_are_pinned(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program can read these files, so their form does not move unseen.

    The predictions follow the frame and the seed, because the trees of a classifier
    differ between machines.
    """
    predicts = XgboostFeature.apply

    def by_frame(self: XgboostFeature, df: pd.DataFrame) -> pd.DataFrame:
        predicted = predicts(self, df)
        block = predicted["frame"] // (3 + self.params.random_state)
        return predicted.assign(predicted_label=(block % 2).astype("int32"))

    monkeypatch.setattr(XgboostFeature, "apply", by_frame)
    folder = tmp_path / "held"
    write_calms21_npy(
        folder / "test1.npy", {"a": {"t1": 120, "t2": 40}}, seed=29, n_classes=2
    )
    write_calms21_npy(folder / "test2.npy", {"a": {"t3": 90}}, seed=31, n_classes=2)
    out = tmp_path / "scored"

    result = _score(study, tmp_path, "--heldout", str(folder), *HELD, "--out", str(out))

    assert result.exit_code == 0, result.stderr
    found = _pinned_files(out.resolve())
    if updating_golden():
        write_golden(GOLDEN_REPORT, found)
    assert found == read_string_golden(GOLDEN_REPORT), regenerate_command(__name__)


def test_the_held_out_data_enters_the_copy_and_never_the_study(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"

    result = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
    )

    assert result.exit_code == 0, result.stderr
    from mosaic.core.dataset import open_dataset

    copy = open_dataset(out / study.manifest_path.name)
    assert {s.id for s in copy.scan_sources("tracks")} == {"calms21", "heldout"}
    assert {s.id for s in study.scan_sources("tracks")} == {"calms21"}
    planned = plan_pipeline(
        open_dataset(study.manifest_path, ensure_roots=False),
        classifier_recipe("clf_a", "clf_b"),
        step_scopes=SCOPES,
        refuse=False,
    )
    assert planned.step("clf_a").coverage.target == {
        ("train", "s1"),
        ("train", "s2"),
        ("train", "s3"),
    }


TRAIN_GROUPS = ["train1", "train2", "train3"]


def _scored_study(base: Path, store: str) -> tuple[Dataset, Recipe]:
    """A study of one sequence per file, run by a recipe that asks for *store*.

    One sequence per file is what a conversion that keeps no table takes.
    """
    study = calms21_dataset(
        base,
        {group: {"a": {f"s{at}": 90}} for at, group in enumerate(TRAIN_GROUPS, 1)},
        seed=11,
        n_classes=2,
    )
    recipe = _storing(store)
    _ = run_pipeline(study, recipe, step_scopes={"labeled": Scope(groups=TRAIN_GROUPS)})
    return study, recipe


def _storing(store: str) -> Recipe:
    """The two-seed classifier recipe, its tracks conversion asking for *store*."""
    document = classifier_recipe("clf_a", "clf_b").model_dump(
        mode="json", exclude_unset=True
    )
    document["steps"][0]["params"]["store"] = store
    return read_recipe(document)


def _score_study(
    study: Dataset, recipe: Recipe, tmp_path: Path, heldout: Path, out: Path
) -> Any:
    return _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        *HELD,
        "--step-scope",
        f"labeled={json.dumps({'groups': TRAIN_GROUPS})}",
        "--out",
        str(out),
        recipe=recipe,
        scopes=False,
    )


def test_a_recipe_that_keeps_no_table_scores_as_one_that_stores_them(
    tmp_path: Path, heldout: Path
) -> None:
    write_calms21_npy(heldout, {"a": {"t1": 90}}, seed=29, n_classes=2)
    scores: dict[str, object] = {}
    for store in ("table", "source"):
        study, recipe = _scored_study(tmp_path / store / "study", store)
        out = tmp_path / store / "scored"

        result = _score_study(study, recipe, tmp_path, heldout, out)

        assert result.exit_code == 0, result.stderr
        [model] = json.loads(result.stdout)["models"]
        scores[store] = [
            (m["run_id"], m["macro_f1"], m["kappa"], m["n_scored"])
            for m in model["members"]
        ]
        copy = open_dataset(out / study.manifest_path.name)
        rows = read_tracks_index(copy)
        cell = "source" if store == "source" else ""
        assert dict(zip(rows["sequence"], rows["storage"], strict=True)) == {
            sequence: cell for sequence in ("s1", "s2", "s3", "t1")
        }
        tables = list(copy.get_root("tracks").rglob("*.parquet"))
        assert len(tables) == (0 if store == "source" else 4)

    assert scores["source"] == scores["table"]


def test_a_held_out_file_that_needs_a_table_names_the_step_to_change(
    tmp_path: Path, heldout: Path
) -> None:
    """``heldout`` holds two sequences, which no conversion without a table reads."""
    study, recipe = _scored_study(tmp_path / "study", "source")
    out = tmp_path / "scored"

    result = _score_study(study, recipe, tmp_path, heldout, out)

    assert result.exit_code != 0
    message = result.stderr.strip().splitlines()[-1]
    assert message.startswith(
        "step 'tracks' of the recipe cannot convert the held-out data without a "
        "stored table: "
    )
    assert "several sequences" in message
    assert message.endswith(
        "Set store: \"table\" on step 'tracks', run the recipe on the dataset "
        "again, delete --out and score again."
    )
    assert "--store" not in message

    stored = _storing("table")
    _ = run_pipeline(study, stored, step_scopes={"labeled": Scope(groups=TRAIN_GROUPS)})
    shutil.rmtree(out)
    again = _score_study(study, stored, tmp_path, heldout, out)
    assert again.exit_code == 0, again.stderr


def test_a_fit_over_every_group_moves_run_ids_and_nothing_is_run(
    tmp_path: Path, heldout: Path
) -> None:
    """With no step scope the templates fit on whatever groups the dataset holds."""
    ds = _study(tmp_path / "study")
    _ = run_pipeline(ds, classifier_recipe("clf_a"))
    out = tmp_path / "scored"

    result = _score(
        ds,
        tmp_path,
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
        recipe=classifier_recipe("clf_a"),
        models={"final": ["clf_a"]},
        scopes=False,
    )

    assert result.exit_code == 1
    assert "RUN IDS CHANGED: labeled" in result.stderr
    assert "RUN IDS CHANGED: clf_a" in result.stderr
    report = json.loads(result.stdout)
    assert {moved["step"] for moved in report["moved"]} == {"labeled", "clf_a"}
    assert report["models"] == []
    assert not (out / SCORES_JSON).exists()


def test_a_dry_run_stops_at_the_comparison_and_the_next_run_continues_from_it(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    held = [
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
    ]
    before = tree_snapshot(study.base_dir)

    dry = _score(study, tmp_path, *held, "--dry-run")

    assert dry.exit_code == 0, dry.stderr
    assert_tree_unchanged(study.base_dir, before)
    planned = json.loads(dry.stdout)
    assert planned["dry_run"] is True
    assert planned["moved"] == []
    assert planned["models"] == []
    assert not (out / SCORES_JSON).exists()
    assert (out / "scoring" / "scoring-recipe.json").exists()

    refused = _score(study, tmp_path, *held)
    assert refused.exit_code == 1
    assert "--reuse" in refused.stderr

    stale = _score(
        study, tmp_path, *held, "--reuse", "--expect-plan", "not-the-fingerprint"
    )
    assert stale.exit_code == 1
    assert not (out / SCORES_JSON).exists()

    final = _score(
        study,
        tmp_path,
        *held,
        "--reuse",
        "--expect-plan",
        planned["plan_fingerprint"],
    )
    assert final.exit_code == 0, final.stderr
    assert json.loads(final.stdout)["models"][0]["name"] == "final"
    assert (out / SCORES_JSON).exists()


def test_copying_the_study_leaves_the_index_locks_it_holds_in_place(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    """The copy reads no index sidecar, because closing a descriptor of one drops its lock."""
    index_path = feature_index_path(study, "clf_a")

    with index_lock(index_path):
        result = _score(
            study,
            tmp_path,
            "--heldout",
            str(heldout),
            "--multi-sequences-per-file",
            "--group-from",
            "filename",
            "--out",
            str(tmp_path / "scored"),
            "--dry-run",
        )
        assert result.exit_code == 0, result.stderr
        assert index_locked_out(index_path), "the copy dropped the study's index lock"


def test_copying_the_study_leaves_the_dataset_lock_holders_behind(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    """The copy reads no holder record, because closing one drops its record lock."""
    out = tmp_path / "scored"

    with shared_dataset_lock(study.base_dir, purpose="a run beside the copy"):
        assert list(dataset_lock_holders_path(study.base_dir).glob("*.json"))
        result = _score(
            study,
            tmp_path,
            "--heldout",
            str(heldout),
            "--multi-sequences-per-file",
            "--group-from",
            "filename",
            "--out",
            str(out),
            "--dry-run",
        )
        assert result.exit_code == 0, result.stderr

    copied = dataset_lock_holders_path(out).glob("*.json")
    assert [r for r in copied if "a run beside the copy" in r.read_text()] == []


def test_a_reused_copy_still_compares_with_the_plan_made_before_the_data_joined(
    tmp_path: Path, heldout: Path
) -> None:
    ds = _study(tmp_path / "study")
    _ = run_pipeline(ds, classifier_recipe("clf_a"))
    out = tmp_path / "scored"
    held = [
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
    ]

    def dry_run(*extra: str) -> Any:
        return _score(
            ds,
            tmp_path,
            *held,
            *extra,
            "--dry-run",
            recipe=classifier_recipe("clf_a"),
            models={"final": ["clf_a"]},
            scopes=False,
        )

    first = dry_run()
    again = dry_run("--reuse")

    assert first.exit_code == again.exit_code == 1
    assert json.loads(again.stdout)["moved"] == json.loads(first.stdout)["moved"] != []


def test_a_test_group_in_the_dataset_is_planned_in_place_by_a_dry_run(
    tmp_path: Path,
) -> None:
    ds = _study(tmp_path / "study", test_inside=True)
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    _ = run_pipeline(ds, classifier_recipe("clf_a"), step_scopes=SCOPES)
    before = tree_snapshot(ds.base_dir)

    result = _score(
        ds,
        tmp_path,
        "--heldout",
        "test",
        "--out",
        str(tmp_path / "scored"),
        "--dry-run",
        recipe=classifier_recipe("clf_a"),
        models={"final": ["clf_a"]},
    )

    assert result.exit_code == 0, result.stderr
    assert_tree_unchanged(ds.base_dir, before)
    assert not (tmp_path / "scored").exists()
    assert json.loads(result.stdout)["heldout_scope"] == {"groups": ["test"]}


def test_a_test_group_in_the_dataset_is_scored_without_adding_anything(
    tmp_path: Path,
) -> None:
    ds = _study(tmp_path / "study", test_inside=True)
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])
    _ = run_pipeline(ds, classifier_recipe("clf_a"), step_scopes=SCOPES)
    out = tmp_path / "scored"

    result = _score(
        ds,
        tmp_path,
        "--heldout",
        "test",
        "--out",
        str(out),
        recipe=classifier_recipe("clf_a"),
        models={"final": ["clf_a"]},
    )

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["heldout_entries"] is None
    assert report["models"][0]["members"][0]["n_scored"] > 0
    assert (out / SCORES_JSON).exists()


@pytest.mark.parametrize(
    ("inside", "group"),
    [(True, "extra"), (False, "extra"), (True, "test")],
    ids=["group", "file", "scored-group"],
)
def test_a_score_says_which_entries_of_unknown_camera_it_leaves_out(
    tmp_path: Path, heldout: Path, inside: bool, group: str
) -> None:
    ds = _study(tmp_path / "study", test_inside=inside)
    ds.set_splits("train", ["train"])
    if inside:
        ds.set_splits("test", ["test"])
    # ``speed`` names no tracks, so it reads them unpinned.
    recipe = classifier_recipe("clf_a")
    speed = {"type": "feature", "id": "speed", "feature": "speed-angvel"}
    recipe = Recipe.model_validate(
        {
            **recipe.model_dump(mode="json"),
            "steps": [
                *recipe.model_dump(mode="json")["steps"],
                {**speed, "inputs": ["tracks"]},
            ],
        }
    )
    _ = run_pipeline(ds, recipe, step_scopes=SCOPES)
    write_media_index(ds, camera_clips((group, "multi", ("left", "right"))))
    blank = add_recorded_variant(
        ds,
        "trex",
        (group, "multi"),
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    # A held-out file is converted and computed, so its scoring reads tracks.
    held = (
        ["--heldout", "test"]
        if inside
        else [
            "--heldout",
            str(heldout),
            "--src-format",
            "calms21_npy",
            "--multi-sequences-per-file",
            "--group-from",
            "filename",
            "--expect-md5",
            md5_of_file(heldout),
        ]
    )

    result = _score(
        ds,
        tmp_path,
        *held,
        "--out",
        str(tmp_path / "scored"),
        recipe=recipe,
        models={"final": ["clf_a"]},
    )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["unknown_camera"] == [
        {"group": group, "sequence": "multi", "tracks_variants": [blank]}
    ]
    assert result.stderr.count("before per-camera tracking") == 1


def test_a_recipe_with_a_step_per_camera_prints_a_score_per_camera(
    tmp_path: Path,
) -> None:
    ds = scored_camera_study(
        tmp_path / "study",
        {("train", "s1"): ["a", "b"], ("test", "t1"): ["a", "b"]},
    )
    out = tmp_path / "scored"

    def score(*flags: str, as_json: bool) -> Any:
        return _score(
            ds,
            tmp_path,
            *("--heldout", "test", "--out", str(out)),
            *flags,
            recipe=scored_camera_recipe("clf_a"),
            models={"final": ["clf_a"]},
            as_json=as_json,
        )

    printed = score(as_json=True)
    shown = score("--reuse", as_json=False)

    assert printed.exit_code == 0, printed.stderr
    report = json.loads(printed.stdout)
    assert [
        (item["name"], item["camera"], [m["step"] for m in item["members"]])
        for item in report["models"]
    ] == [("final", "a", ["clf_a@a"]), ("final", "b", ["clf_a@b"])]
    assert json.loads((out / SCORES_JSON).read_text())["models"] == report["models"]
    assert "warning: final is scored once per camera, a and b." in printed.stderr
    assert shown.exit_code == 0, shown.stderr
    assert "[final] camera a\n" in shown.stdout
    assert "[final] camera b\n" in shown.stdout


def _no_evaluation_reading(monkeypatch: pytest.MonkeyPatch, run_id: str | None) -> None:
    """Make each evaluation of the answer *run_id* raise."""
    computes = EvaluateLabels.apply

    def apply(self: EvaluateLabels, df: pd.DataFrame) -> pd.DataFrame:
        [read] = self.inputs.feature_inputs
        if read.run_id == run_id:
            raise RuntimeError("no overlap")
        return computes(self, df)

    monkeypatch.setattr(EvaluateLabels, "apply", apply)


def test_a_camera_whose_evaluation_is_lost_is_a_warning_of_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scored_camera_study(
        tmp_path / "study",
        {("train", "s1"): ["a", "b"], ("test", "t1"): ["a", "b"]},
    )
    asked = ("--heldout", "test", "--out", str(tmp_path / "scored"))
    recipe = scored_camera_recipe("clf_a")
    models = {"final": ["clf_a"]}
    planned = _score(ds, tmp_path, *asked, "--dry-run", recipe=recipe, models=models)
    failing = json.loads(planned.stdout)["steps_before"]["clf_a@b"]["run_id"]
    _no_evaluation_reading(monkeypatch, failing)

    result = _score(ds, tmp_path, *asked, recipe=recipe, models=models)

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    assert [item["camera"] for item in report["models"]] == ["a"]
    [unscored] = report["unscored"]
    assert (unscored["name"], unscored["camera"]) == ("final", "b")
    assert unscored["reason"].startswith("test__clf_a@b did not finish (")
    assert "warning: test__clf_a@b did not finish" in result.stderr


def test_a_lost_evaluation_of_a_recipe_without_cameras_ends_the_command(
    study: Dataset, heldout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = classifier_recipe("clf_a", "clf_b")
    failing = plan_pipeline(study, recipe, step_scopes=SCOPES).step("clf_b").run_id
    _no_evaluation_reading(monkeypatch, failing)
    out = tmp_path / "scored"

    result = _score(
        study, tmp_path, "--heldout", str(heldout), *HELD, "--out", str(out)
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, AllEntriesFailed)
    assert not (out / SCORES_JSON).exists()


def test_a_fit_over_the_test_group_is_refused_by_the_planner_before_anything_is_added(
    tmp_path: Path,
) -> None:
    ds = _study(tmp_path / "study", test_inside=True)
    _ = ds.convert_all_tracks()
    ds.set_splits("train", ["train"])
    ds.set_splits("test", ["test"])

    result = _score(
        ds,
        tmp_path,
        "--heldout",
        "test",
        "--out",
        str(tmp_path / "scored"),
        "--dry-run",
        recipe=classifier_recipe("clf_a"),
        models={"final": ["clf_a"]},
        scopes=False,
    )

    assert result.exit_code == 1
    assert "held-out group(s) 'test' (test)" in result.stderr


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--heldout", "nowhere"], "neither an existing path nor a group"),
        (["--heldout", "{heldout}", "--expect-md5", "0" * 32], "expected md5"),
        (["--heldout", "{heldout}", "--src-format", "boris_csv"], "differs"),
    ],
)
def test_a_heldout_that_does_not_fit_is_refused(
    study: Dataset,
    heldout: Path,
    tmp_path: Path,
    flags: list[str],
    message: str,
) -> None:
    out = tmp_path / "scored"
    given = [flag.replace("{heldout}", str(heldout)) for flag in flags]

    result = _score(study, tmp_path, *given, "--out", str(out))

    assert result.exit_code == 1
    assert message in result.stderr


def test_answers_must_name_a_feature_step_of_the_recipe(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    result = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        "--out",
        str(tmp_path / "scored"),
        models={"final": ["no_such_step"]},
    )

    assert result.exit_code == 1
    assert "'no_such_step'" in result.stderr
    assert not (tmp_path / "scored").exists()


def test_the_answers_name_at_least_one_step_per_model() -> None:
    with pytest.raises(ValueError, match="lists no step"):
        _ = ScoreAnswers.model_validate({"models": {"final": []}})
    with pytest.raises(ValueError, match="no model"):
        _ = ScoreAnswers.model_validate({"models": {}})


def test_a_rerun_after_a_partly_failed_conversion_scores_every_held_out_file(
    study: Dataset, tmp_path: Path
) -> None:
    folder = tmp_path / "held"
    write_calms21_npy(folder / "test1.npy", {"a": {"t1": 90}}, seed=29, n_classes=2)
    _ = (folder / "test2.npy").write_bytes(b"not an array")
    out = tmp_path / "scored"
    flags = [
        "--heldout",
        str(folder),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
    ]

    first = _score(study, tmp_path, *flags)
    write_calms21_npy(folder / "test2.npy", {"a": {"t2": 90}}, seed=31, n_classes=2)
    again = _score(study, tmp_path, *flags, "--reuse")

    assert first.exit_code == 1
    assert "did not convert" in first.stderr
    assert "delete --out and start again" in first.stderr
    assert again.exit_code == 0, again.stderr
    report = json.loads(again.stdout)
    assert report["heldout_scope"] == {"groups": ["test1", "test2"]}
    assert report["heldout_entries"] == 2
    assert {m["n_scored"] for m in report["models"][0]["members"]} == {180}


def test_a_reused_copy_is_refused_for_other_held_out_data(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other" / "other.npy"
    write_calms21_npy(other, HELDOUT_SEQUENCES, seed=3, n_classes=2)
    out = tmp_path / "scored"
    shared = ["--multi-sequences-per-file", "--group-from", "filename"]

    first = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        *shared,
        "--out",
        str(out),
        "--dry-run",
    )
    again = _score(
        study, tmp_path, "--heldout", str(other), *shared, "--out", str(out), "--reuse"
    )

    assert first.exit_code == 0, first.stderr
    assert again.exit_code == 1
    assert "other --heldout data or step scopes" in again.stderr


def test_a_recipe_step_that_only_scores_does_not_stop_the_scoring(
    tmp_path: Path, heldout: Path
) -> None:
    own_evaluation: dict[str, Any] = {
        "id": "cv_eval",
        "type": "feature",
        "feature": "evaluate-labels",
        "inputs": [{"step": "clf_a"}],
        "params": {"labels": {"step": "labels"}, "perspective": 0},
    }
    base = classifier_recipe("clf_a")
    recipe = Recipe.model_validate(
        {
            **base.model_dump(mode="json"),
            "steps": [*base.model_dump(mode="json")["steps"], own_evaluation],
        }
    )
    ds = _study(tmp_path / "study")
    _ = run_pipeline(ds, recipe, step_scopes=SCOPES)

    result = _score(
        ds,
        tmp_path,
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(tmp_path / "scored"),
        recipe=recipe,
        models={"final": ["clf_a"]},
    )

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["moved"] == []
    assert any("cv_eval" in warning for warning in report["warnings"])
    assert report["models"][0]["members"][0]["n_scored"] > 0


def _runs_nothing(*_arguments: object, **_options: object) -> None:
    """Stand in for ``run_pipeline`` and leave the stored runs as they are."""


def test_a_score_reads_a_drifted_evaluation_run(
    study: Dataset,
    heldout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A drifted evaluation run is still read: superseded is not invalid."""
    out = tmp_path / "scored"
    held = ["--heldout", str(heldout), *HELD, "--out", str(out)]
    first = _score(study, tmp_path, *held)
    assert first.exit_code == 0, first.stderr
    [member, *_] = json.loads(first.stdout)["models"][0]["members"]
    copy = open_dataset(out / study.manifest_path.name)
    [run_root] = copy.get_root("features").glob(f"*/{member['run_id']}")
    # The held-out entry's tracks moved under the run: its row records another
    # composition than the one its inputs record now.
    index_path = feature_index_path(copy, run_root.parent.name)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    own = rows["run_id"] == member["run_id"]
    moved = own & (rows["sequence"] == rows.loc[own, "sequence"].iloc[0])
    rows.loc[moved, "consumed_tracks_composition"] = "converted-before"
    rows.to_csv(index_path, index=False)
    monkeypatch.setattr(score_module, "run_pipeline", _runs_nothing)

    again = _score(study, tmp_path, *held, "--reuse")

    assert again.exit_code == 0, again.stderr
    report = json.loads(again.stdout)
    assert not any("did not finish" in warning for warning in report["warnings"])
    assert report["models"][0]["members"][0]["n_scored"] > 0
    scoring = Recipe.model_validate_json(
        (out / "scoring" / "scoring-recipe.json").read_text()
    )
    evaluations = [
        step.id for step in scoring.steps if step.id.startswith(EVALUATION_PREFIX)
    ]
    plan = plan_pipeline(
        open_dataset(out / study.manifest_path.name),
        scoring,
        step_scopes={
            **SCOPES,
            **{step: Scope(groups=["test"]) for step in evaluations},
        },
    )
    drifted = [plan.step(step) for step in evaluations if plan.step(step).drift_work]
    assert [planned.status for planned in drifted] == ["complete-but-drifted"]


def test_the_protocol_reaches_each_evaluation() -> None:
    protocol = ScoreProtocol(
        perspective="pooled",
        average_over=[0, 1],
        classes=[0, 1, 2],
        prediction_column="label",
    )

    assert protocol.evaluation_params("labels") == {
        "labels": {"step": "labels"},
        "perspective": "pooled",
        "average_over": [0, 1],
        "classes": [0, 1, 2],
        "prediction_column": "label",
    }
    assert ScoreProtocol().evaluation_params("labels") == {"labels": {"step": "labels"}}


def _held_flags(heldout: Path, out: Path) -> list[str]:
    return [
        "--heldout",
        str(heldout),
        "--multi-sequences-per-file",
        "--group-from",
        "filename",
        "--out",
        str(out),
    ]


def test_reuse_refuses_a_directory_that_is_not_a_finished_copy_of_this_study(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    truncated = tmp_path / "truncated"
    truncated.mkdir()
    _ = (truncated / study.manifest_path.name).write_bytes(
        study.manifest_path.read_bytes()
    )
    other = _study(tmp_path / "other")
    before = tree_snapshot(other.base_dir)

    for out in (truncated, other.base_dir):
        result = _score(
            study, tmp_path, *_held_flags(heldout, out), "--reuse", "--dry-run"
        )

        assert result.exit_code == 1
        assert "is not a complete scoring copy of this study" in result.stderr
    assert_tree_unchanged(other.base_dir, before)
    assert list(truncated.iterdir()) == [truncated / study.manifest_path.name]


def test_reuse_refuses_a_copy_made_of_another_study(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    first = _score(study, tmp_path, *_held_flags(heldout, out), "--dry-run")
    assert first.exit_code == 0, first.stderr
    marker = out / "scoring" / "copy-complete"
    _ = marker.write_text("another-study", encoding="utf-8")

    again = _score(study, tmp_path, *_held_flags(heldout, out), "--reuse", "--dry-run")

    assert again.exit_code == 1
    assert "is not a complete scoring copy of this study" in again.stderr


def test_a_bad_heldout_group_is_refused_before_the_study_is_copied(
    study: Dataset, tmp_path: Path
) -> None:
    out = tmp_path / "scored"

    result = _score(study, tmp_path, "--heldout", "nowhere", "--out", str(out))

    assert result.exit_code == 1
    assert "neither an existing path nor a group" in result.stderr
    assert not out.exists()


def test_a_dry_run_checks_the_plan_it_was_told_to_expect(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    held = _held_flags(heldout, out)
    first = _score(study, tmp_path, *held, "--dry-run")
    fingerprint = json.loads(first.stdout)["plan_fingerprint"]

    stale = _score(
        study, tmp_path, *held, "--reuse", "--dry-run", "--expect-plan", "stale"
    )
    current = _score(
        study, tmp_path, *held, "--reuse", "--dry-run", "--expect-plan", fingerprint
    )

    assert stale.exit_code == 1
    assert fingerprint in stale.stderr
    assert current.exit_code == 0, current.stderr


def test_reuse_with_another_recipe_says_so(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"
    held = _held_flags(heldout, out)
    first = _score(study, tmp_path, *held, "--dry-run")
    assert first.exit_code == 0, first.stderr
    # The first attempt converted the held-out data into the copy.
    again = _score(
        study,
        tmp_path,
        *held,
        "--reuse",
        recipe=classifier_recipe("clf_a"),
        models={"final": ["clf_a"]},
    )

    assert again.exit_code == 1
    assert "holds the plan of another recipe" in again.stderr


def test_a_mistyped_answers_path_and_a_bad_answers_body_are_said_plainly(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    held = ["--heldout", str(heldout), "--out", str(tmp_path / "scored")]
    bad = tmp_path / "bad.json"
    _ = bad.write_text('{"models": {"final": []}}', encoding="utf-8")

    missing = _score(study, tmp_path, *held, "--answers", str(tmp_path / "nope.json"))
    body = _score(study, tmp_path, *held, "--answers", str(bad))

    assert missing.exit_code == 1
    assert "is not a file and not inline JSON" in missing.stderr
    assert "Invalid JSON" not in missing.stderr
    assert body.exit_code == 1
    assert "lists no step" in body.stderr
    assert "pydantic" not in body.stderr
    assert "errors.pydantic.dev" not in body.stderr


def test_a_step_scope_that_names_tags_selects_the_training_entries(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    """The scope the recipe was run with is given as the tags that hold its entries."""
    _ = write_tags(
        study,
        tag_table(
            {("train", sequence): {"split": "fit"} for sequence in ("s1", "s2", "s3")},
            {"split": "categorical"},
        ),
    )
    before = tree_snapshot(study.base_dir)
    arguments = [
        "pipeline",
        "score",
        "--manifest",
        str(study.manifest_path),
        *_write(tmp_path, classifier_recipe("clf_a", "clf_b"), {"final": ["clf_a"]}),
        *PROTOCOL,
        "--step-scope",
        'labeled={"sequence_tags": {"split": ["fit"]}}',
        *_held_flags(heldout, tmp_path / "scored"),
        "--dry-run",
        "--json",
    ]

    result = runner.invoke(app, arguments)

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["moved"] == []
    assert_tree_unchanged(study.base_dir, before)


def test_a_step_scope_that_names_an_unknown_tag_is_refused(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    _ = write_tags(
        study,
        tag_table({("train", "s1"): {"split": "fit"}}, {"split": "categorical"}),
    )

    result = _score(
        study,
        tmp_path,
        *_held_flags(heldout, tmp_path / "scored"),
        "--step-scope",
        'labeled={"sequence_tags": {"arm": ["fit"]}}',
        scopes=False,
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout)["kind"] == "invalid"
    assert "'arm'" in json.loads(result.stdout)["message"]


# --- a recipe scope ------------------------------------------------------------------


def _train_scoped() -> Recipe:
    """The classifier recipe whose fit is scoped to the role ``train``."""
    return with_step_scope(
        classifier_recipe("clf_a", "clf_b"), "labeled", {"roles": ["train"]}
    )


def _score_scoped(study: Dataset, heldout: Path, out: Path, *flags: str) -> Any:
    """Score :func:`_train_scoped` on *heldout*, with *flags* and no other scope."""
    study.set_splits("train", ["train"])
    return _score(
        study,
        out.parent,
        "--heldout",
        str(heldout),
        *HELD,
        "--out",
        str(out),
        *flags,
        recipe=_train_scoped(),
        scopes=False,
    )


def test_a_recipe_scope_scores_without_flags(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    named = _score_scoped(study, heldout, tmp_path / "named")
    flagged = _score(
        study,
        tmp_path,
        "--heldout",
        str(heldout),
        *HELD,
        "--out",
        str(tmp_path / "flagged"),
    )

    assert named.exit_code == 0, named.stderr
    assert flagged.exit_code == 0, flagged.stderr
    report, with_flags = json.loads(named.stdout), json.loads(flagged.stdout)
    assert report["moved"] == with_flags["moved"] == []
    assert report["models"] == with_flags["models"]
    # The copy reuses the runs that the study holds.
    assert not any("not complete before" in each for each in report["warnings"])


def test_added_files_do_not_join_a_recipe_scope_without_a_role(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    out = tmp_path / "scored"

    result = _score_scoped(study, heldout, out)

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["moved"] == []
    assert report["heldout_scope"] == {"groups": ["test"]}
    copy = open_dataset(out / study.manifest_path.name, ensure_roots=False)
    plan = plan_pipeline(copy, _train_scoped(), refuse=False)
    assert plan.step("labeled").coverage.target == {
        ("train", "s1"),
        ("train", "s2"),
        ("train", "s3"),
    }
    assert ("test", "t1") in plan.scope


def test_a_callers_scope_replaces_a_recipe_scope_of_a_score(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    """The study holds no fit over two of its three training sequences."""
    _ = save_selection(study, "pair", [("train", "s1"), ("train", "s2")])

    result = _score_scoped(
        study,
        heldout,
        tmp_path / "scored",
        "--step-scope",
        'labeled={"selection": "pair"}',
    )

    assert result.exit_code == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["moved"] == []
    assert report["steps_before"]["labeled"]["status"] != "complete"
    assert report["models"]


def test_a_removed_recipe_scope_moves_the_fit_of_a_score(
    study: Dataset, heldout: Path, tmp_path: Path
) -> None:
    result = _score_scoped(
        study, heldout, tmp_path / "scored", "--step-scope", "labeled={}"
    )

    assert result.exit_code == 1
    assert "RUN IDS CHANGED: labeled" in result.stderr
    report = json.loads(result.stdout)
    assert "labeled" in {moved["step"] for moved in report["moved"]}
    assert report["models"] == []
