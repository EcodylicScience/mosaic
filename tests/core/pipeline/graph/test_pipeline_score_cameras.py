"""A recipe whose steps expand per camera is scored one camera at a time.

Every entry has one label file, which names no camera, so each camera's answer is scored
against the labels of its entry. A score read from the run of another camera looks like
any other score, so the tests compare it with the score of a recipe that names the
camera itself.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.evaluate_labels import EvaluateLabels
from mosaic.core.dataset import Dataset
from mosaic.core.evaluation import EvaluationReport
from mosaic.core.pipeline.graph import (
    Plan,
    PlannedStep,
    Recipe,
    ScoreAnswers,
    ScoreProtocol,
    ScoreRefused,
    ScoreResult,
    plan_pipeline,
    score_heldout,
)
from mosaic.core.pipeline.graph import score as score_module
from mosaic.core.pipeline.graph.score import (
    SCORES_JSON,
    GroupScore,
    ModelScore,
    MovedRunId,
)
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    SCORED_FRAMES,
    assert_tree_unchanged,
    scored_camera_recipe,
    scored_camera_study,
    tree_snapshot,
    with_fixed_camera,
)

register_ops()

type _Alter = Callable[[Plan], Plan]

TRAIN: Final = Scope(groups=["train"])
SCOPES: Final = {"labeled": TRAIN}
PROTOCOL: Final = ScoreProtocol(perspective=0, average_over=[0, 1])
TWO_CAMERAS: Final = {
    ("train", "s1"): ["a", "b"],
    ("train", "s2"): ["b", "a"],
    ("test", "t1"): ["a", "b"],
    ("test", "t2"): ["a", "b"],
}
BOTH_KINDS: Final = {
    **TWO_CAMERAS,
    ("train", "s3"): ["x"],
    ("test", "t3"): ["x"],
}
SINGLE_TEST: Final = {
    ("train", "s1"): ["a", "b"],
    ("train", "s3"): ["x"],
    ("test", "t3"): ["x"],
}
CLASSIFIED: Final = scored_camera_recipe("classify")
CAUTION: Final = (
    "clf is scored once per camera, a and b. They film the same animals at the same "
    "time, so the scores are not independent and are not averaged. The labels name no "
    "camera, and each camera is scored against the labels of its entry. Read only the "
    "camera that the labels were made on, unless they hold for every camera"
)


def _score(
    study: Dataset,
    out: Path,
    recipe: Recipe = CLASSIFIED,
    models: Mapping[str, list[str]] | None = None,
    *,
    protocol: ScoreProtocol = PROTOCOL,
    step_scopes: Mapping[str, Scope] | None = None,
    dry_run: bool = False,
) -> ScoreResult:
    return score_heldout(
        study,
        recipe,
        answers=ScoreAnswers(models=dict(models or {"clf": ["classify"]})),
        heldout="test",
        out=out,
        protocol=protocol,
        step_scopes={**SCOPES, **(step_scopes or {})},
        dry_run=dry_run,
    )


def _items(result: ScoreResult, name: str) -> list[tuple[str | None, list[str]]]:
    """The camera and the scored steps of each item of *name*, in order."""
    return [
        (model.camera, [member.step for member in model.members])
        for model in result.models
        if model.name == name
    ]


def _item(result: ScoreResult, name: str, camera: str | None) -> ModelScore:
    [found] = [
        model for model in result.models if (model.name, model.camera) == (name, camera)
    ]
    return found


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """Two training and two test entries, each of the cameras ``a`` and ``b``."""
    return scored_camera_study(tmp_path_factory.mktemp("two") / "study", TWO_CAMERAS)


@pytest.fixture(scope="module")
def scored(study: Dataset, tmp_path_factory: pytest.TempPathFactory) -> ScoreResult:
    """Two seeds per camera, and a chain over the tracks of ``a`` that its steps name."""
    recipe = with_fixed_camera(
        scored_camera_recipe("classify", "classify_2"), "classify", "a"
    )
    return _score(
        study,
        tmp_path_factory.mktemp("scored") / "out",
        recipe,
        {
            "clf": ["classify", "classify_2"],
            "beside": ["classify", "classify_a"],
        },
        protocol=ScoreProtocol(
            perspective=0, average_over=[0, 1], bootstrap=20, bootstrap_seed=3
        ),
        step_scopes={"labeled_a": TRAIN},
    )


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> ScoreResult:
    """A scoring over entries of one camera and of two.

    The step ``spare`` fits on the one training entry of one camera, so its ids for
    ``a`` and ``b`` cover no entry.
    """
    base = tmp_path_factory.mktemp("mixed")
    document = CLASSIFIED.model_dump(mode="json")
    [labeled] = [step for step in document["steps"] if step["id"] == "labeled"]
    recipe = Recipe.model_validate(
        {**document, "steps": [*document["steps"], {**labeled, "id": "spare"}]}
    )
    return _score(
        scored_camera_study(base / "study", BOTH_KINDS),
        base / "out",
        recipe,
        step_scopes={"spare": Scope(entries=[("train", "s3")])},
    )


# --- The scores of each camera ----------------------------------------------------


@pytest.mark.parametrize("camera", ["a", "b"])
def test_a_camera_scores_as_a_recipe_that_names_its_tracks(
    study: Dataset, scored: ScoreResult, tmp_path: Path, camera: str
) -> None:
    named = _score(
        study,
        tmp_path / "out",
        scored_camera_recipe("classify", "classify_2", camera=camera),
        {"clf": ["classify", "classify_2"]},
        protocol=ScoreProtocol(
            perspective=0, average_over=[0, 1], bootstrap=20, bootstrap_seed=3
        ),
    )

    [expected] = named.models
    assert expected.camera is None
    found = _item(scored, "clf", camera)
    assert [member.step for member in found.members] == [
        f"classify@{camera}",
        f"classify_2@{camera}",
    ]
    assert [member.evaluation for member in found.members] == [
        f"test__classify@{camera}",
        f"test__classify_2@{camera}",
    ]
    ids = {"step", "evaluation"}
    assert [member.model_dump(exclude=ids) for member in found.members] == [
        member.model_dump(exclude=ids) for member in expected.members
    ]
    assert found.model_dump(exclude={"camera", "members"}) == expected.model_dump(
        exclude={"camera", "members"}
    )


def test_the_two_cameras_answer_differently(scored: ScoreResult) -> None:
    assert (
        _item(scored, "clf", "a").macro_f1_mean
        != _item(scored, "clf", "b").macro_f1_mean
    )


def test_a_name_of_two_seeds_has_a_mean_for_each_camera(scored: ScoreResult) -> None:
    assert _items(scored, "clf") == [
        ("a", ["classify@a", "classify_2@a"]),
        ("b", ["classify@b", "classify_2@b"]),
    ]
    for camera in ("a", "b"):
        item = _item(scored, "clf", camera)
        scores = [member.macro_f1 or 0.0 for member in item.members]
        assert item.macro_f1_mean == pytest.approx(statistics.mean(scores))
        assert item.macro_f1_sd == pytest.approx(statistics.stdev(scores))


def test_a_member_counts_the_rows_of_its_camera_alone(scored: ScoreResult) -> None:
    for camera in ("a", "b"):
        for member in _item(scored, "clf", camera).members:
            assert member.per_group.keys() == {"test"}
            pooled = member.per_group["test"]
            assert pooled.n_entries == 2
            assert pooled.n_scored == member.n_scored <= 2 * SCORED_FRAMES
            assert pooled.macro_f1 == member.macro_f1
            assert member.bootstrap is not None
            assert member.bootstrap.n_entries == 2


def test_a_step_that_names_its_tracks_has_an_item_without_a_camera(
    scored: ScoreResult,
) -> None:
    assert _items(scored, "beside") == [
        (None, ["classify_a"]),
        ("a", ["classify@a"]),
        ("b", ["classify@b"]),
    ]
    [fixed] = _item(scored, "beside", None).members
    [expanded] = _item(scored, "beside", "a").members
    ids = {"step", "evaluation"}
    assert fixed.model_dump(exclude=ids) == expanded.model_dump(exclude=ids)


def test_the_entries_of_one_camera_have_an_item_before_the_cameras(
    mixed: ScoreResult,
) -> None:
    assert _items(mixed, "clf") == [
        ("", ["classify"]),
        ("a", ["classify@a"]),
        ("b", ["classify@b"]),
    ]
    counted = {
        item.camera: item.members[0].per_group["test"].n_entries
        for item in mixed.models
    }
    assert counted == {"": 1, "a": 2, "b": 2}


# --- The files --------------------------------------------------------------------


def test_an_item_names_its_camera_in_the_files(scored: ScoreResult) -> None:
    written = json.loads(Path(scored.files[0]).read_text(encoding="utf-8"))

    assert Path(scored.files[0]).name == SCORES_JSON
    keys = [(item["name"], item.get("camera", "none")) for item in written["models"]]
    assert keys == [
        ("clf", "a"),
        ("clf", "b"),
        ("beside", "none"),
        ("beside", "a"),
        ("beside", "b"),
    ]
    assert list(written["models"][0])[:3] == ["name", "camera", "members"]


def test_the_table_heads_a_block_with_its_name_and_camera(
    scored: ScoreResult, mixed: ScoreResult
) -> None:
    def heads(result: ScoreResult) -> list[str]:
        return [line for line in result.table.splitlines() if line.startswith("[")]

    assert heads(scored) == [
        "[clf] camera a",
        "[clf] camera b",
        "[beside]",
        "[beside] camera a",
        "[beside] camera b",
    ]
    assert heads(mixed) == [
        "[clf] entries of one camera",
        "[clf] camera a",
        "[clf] camera b",
    ]


def test_the_block_by_group_names_the_camera(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_group_scores = score_module.run_group_scores

    def twice(
        ds: Dataset, storage: str, run_id: str, report: EvaluationReport
    ) -> dict[str, GroupScore]:
        [score] = run_group_scores(ds, storage, run_id, report).values()
        return {"test": score, "more": score}

    monkeypatch.setattr(score_module, "run_group_scores", twice)

    result = _score(study, tmp_path / "out")

    assert [line for line in result.table.splitlines() if "by group" in line] == [
        "[clf] camera a by group",
        "[clf] camera b by group",
    ]


# --- What is not planned over any entry ---------------------------------------------


def test_an_id_without_an_entry_is_not_a_step_to_score_or_to_finish(
    mixed: ScoreResult,
) -> None:
    assert "spare" in mixed.steps_before
    assert {"spare@a", "spare@b"}.isdisjoint(mixed.steps_before)
    assert not any("spare@" in warning for warning in mixed.warnings)


def test_only_entries_of_one_camera_give_one_item_and_no_caution(
    tmp_path: Path,
) -> None:
    study = scored_camera_study(tmp_path / "study", SINGLE_TEST)

    result = _score(study, tmp_path / "out")

    assert _items(result, "clf") == [("", ["classify"])]
    assert not any("did not finish" in warning for warning in result.warnings)
    assert not any("camera" in warning for warning in result.warnings)


def test_a_test_entry_of_one_camera_has_no_fit_to_apply(tmp_path: Path) -> None:
    study = scored_camera_study(
        tmp_path / "study", {("train", "s1"): ["a", "b"], ("test", "t3"): ["x"]}
    )

    with pytest.raises(ScoreRefused, match="classify"):
        _ = _score(study, tmp_path / "out")

    assert not list((tmp_path / "out" / "features").rglob("*.parquet"))


# --- The caution ------------------------------------------------------------------


def test_a_dry_run_in_place_cautions_and_writes_nothing(
    study: Dataset, tmp_path: Path
) -> None:
    before = tree_snapshot(study.base_dir)

    result = _score(study, tmp_path / "out", dry_run=True)

    assert [found for found in result.warnings if "clf" in found] == [CAUTION]
    assert result.models == []
    assert_tree_unchanged(study.base_dir, before)
    assert not (tmp_path / "out").exists()


def test_the_caution_names_the_entries_of_one_camera_beside_the_cameras(
    mixed: ScoreResult,
) -> None:
    [caution] = [found for found in mixed.warnings if found.startswith("clf ")]
    assert caution.startswith(
        "clf is scored once per camera, a and b, and once for the entries with one "
        "camera. The cameras film the same animals at the same time"
    )


def _same(plan: Plan) -> Plan:
    return plan


def _altering(step_id: str, **changes: object) -> _Alter:
    """Replace fields of one step of a plan."""

    def alter(plan: Plan) -> Plan:
        steps = [
            replace(step, **changes) if step.step_id == step_id else step
            for step in plan.steps
        ]
        return replace(plan, steps=tuple(steps))

    return alter


def _dropping(step_id: str) -> _Alter:
    """Take one step out of a plan."""

    def alter(plan: Plan) -> Plan:
        kept = [step for step in plan.steps if step.step_id != step_id]
        return replace(plan, steps=tuple(kept))

    return alter


def _copying(step_id: str, copy_id: str, **changes: object) -> _Alter:
    """Add a copy of one step to a plan under *copy_id*, with *changes*."""

    def alter(plan: Plan) -> Plan:
        copied: PlannedStep = replace(plan.step(step_id), step_id=copy_id, **changes)
        return replace(plan, steps=(*plan.steps, copied))

    return alter


def _alter_plans(
    monkeypatch: pytest.MonkeyPatch,
    *,
    before: _Alter = _same,
    after: _Alter = _same,
) -> None:
    """Alter the plan before the held-out data joins and every later one."""
    alters = iter([before])

    def planned(
        ds: Dataset, recipe: Recipe, *, step_scopes: Mapping[str, Scope], refuse: bool
    ) -> Plan:
        plan = plan_pipeline(ds, recipe, step_scopes=step_scopes, refuse=refuse)
        return next(alters, after)(plan)

    monkeypatch.setattr(score_module, "plan_pipeline", planned)


def test_the_caution_names_no_camera_whose_evaluation_covers_nothing(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _alter_plans(monkeypatch, after=_altering("test__classify@b", emptied=True))

    result = _score(study, tmp_path / "out", dry_run=True)

    assert [found for found in result.warnings if found.startswith("clf ")] == [
        "clf is scored for camera a. The labels name no camera, and the camera is "
        "scored against the labels of its entry"
    ]


def test_a_camera_whose_evaluation_does_not_finish_has_no_item(
    study: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = _score(study, tmp_path / "out", dry_run=True)
    failing = planned.steps_before["classify@b"]["run_id"]
    computes = EvaluateLabels.apply

    def apply(self: EvaluateLabels, df: pd.DataFrame) -> pd.DataFrame:
        [read] = self.inputs.feature_inputs
        if read.run_id == failing and df["sequence"].iloc[0] == "t2":
            raise RuntimeError("the evaluation of camera b fails")
        return computes(self, df)

    monkeypatch.setattr(EvaluateLabels, "apply", apply)

    result = _score(study, tmp_path / "out")

    assert _items(result, "clf") == [("a", ["classify@a"])]
    assert [found for found in result.warnings if "did not finish" in found] == [
        "test__classify@b did not finish (partial); no score"
    ]


# --- What moved -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "moved"),
    [
        pytest.param(
            _same,
            _altering("labeled@a", run_id="0.1-moved"),
            [("labeled@a", True, True)],
            id="moved",
        ),
        pytest.param(
            _same,
            _dropping("labeled@b"),
            [("labeled@b", True, False)],
            id="gone",
        ),
        pytest.param(
            _dropping("labeled@a"),
            _same,
            [("labeled@a", False, True)],
            id="new",
        ),
        pytest.param(
            _same,
            _copying("labeled@a", "labeled@c", run_id=None, emptied=True),
            [],
            id="new-over-no-entry",
        ),
        pytest.param(
            _dropping("heading@a"),
            _same,
            [],
            id="new-that-fits-nothing",
        ),
    ],
)
def test_a_fit_that_was_not_planned_before_stops_the_scoring(
    study: Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: _Alter,
    after: _Alter,
    moved: list[tuple[str, bool, bool]],
) -> None:
    """Each of *moved* is a step, whether it had a run id and whether it has one."""
    genuine = _score(study, tmp_path / "out", dry_run=True)
    _alter_plans(monkeypatch, before=before, after=after)

    result = _score(study, tmp_path / "out", dry_run=True)

    def run_id(step: str, known: bool) -> str | None:
        return genuine.steps_before[step]["run_id"] if known else None

    assert result.moved == [
        MovedRunId(
            step=step,
            before=run_id(step, had),
            after="0.1-moved" if had and has else run_id(step, has),
        )
        for step, had, has in moved
    ]
